// macOS guard for local inference checks. No MLX or Python dependency.
// zig build install-bench-glimmer
// zig-out/bin/guard-memory LOG.csv [--limit BYTES] [--reserve BYTES] -- COMMAND ...
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <mach/mach.h>
#include <signal.h>
#include <spawn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/proc_info.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;
typedef unsigned long long Bytes;
static const Bytes max_bytes = 48000000000ULL, min_available = 20000000000ULL;
static volatile sig_atomic_t interrupted;
static void stop(int sig) { interrupted = sig; }

struct Sample {
    Bytes footprint, resident, free, available;
    int processes;
};

static bool memory(mach_port_t host, struct Sample *s) {
    vm_statistics64_data_t vm = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count) != KERN_SUCCESS ||
        count < HOST_VM_INFO64_REV1_COUNT) return false;
    // Speculative file pages are already included in free_count. Treat
    // the smaller of inactive pages and remaining file-backed pages as
    // an estimate of reclaimable cache. Log raw free pages separately.
    Bytes files = vm.external_page_count;
    files = files > vm.speculative_count ? files - vm.speculative_count : 0;
    s->free = (Bytes)vm.free_count * vm_kernel_page_size;
    s->available = s->free + (files < vm.inactive_count ? files : vm.inactive_count) * vm_kernel_page_size;
    return true;
}

// A Zig or Python launcher can run the model in a subprocess. Only the
// private process group we created is monitored or ever signalled.
static bool read_group(pid_t leader, struct Sample *s) {
    pid_t pids[1024];
    int n = proc_listpids(PROC_PGRP_ONLY, (uint32_t)leader, pids, sizeof pids);
    if (n <= 0 || n >= (int)sizeof pids) return false;
    bool found = false;
    for (int i = 0; i < n / (int)sizeof(pid_t); ++i) {
        pid_t pid = pids[i];
        if (pid <= 0) continue;
        struct rusage_info_v0 usage;
        if (proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&usage) != 0) {
            // A short-lived worker can exit between the two calls.
            if (pid != leader && getpgid(pid) != leader) continue;
            return false;
        }
        found |= pid == leader;
        s->footprint += usage.ri_phys_footprint;
        s->resident += usage.ri_resident_size;
        ++s->processes;
    }
    return found;
}

static int usage(void) {
    fputs("usage: guard-memory NEW.csv [--limit BYTES] [--reserve BYTES] -- COMMAND ...\n"
          "Limits may only tighten the 48 GB footprint and 20 GB available defaults.\n", stderr);
    return 2;
}

int main(int argc, char **argv) {
    Bytes limit = max_bytes, reserve = min_available;
    int i = 2;
    for (; i + 1 < argc && strcmp(argv[i], "--"); i += 2) {
        char *end;
        errno = 0;
        Bytes n = strtoull(argv[i + 1], &end, 10);
        if (errno || !n || *end || *argv[i + 1] == '-') return usage();
        if (!strcmp(argv[i], "--limit") && n <= max_bytes) limit = n;
        else if (!strcmp(argv[i], "--reserve") && n >= min_available) reserve = n;
        else return usage();
    }
    if (i + 1 >= argc || strcmp(argv[i], "--") || !*argv[i + 1]) return usage();
    ++i;
    FILE *log = fopen(argv[1], "wx");
    if (!log) { perror("guard log"); return 2; }
    fcntl(fileno(log), F_SETFD, FD_CLOEXEC);
    setvbuf(log, NULL, _IOLBF, 0);
    fprintf(log, "mono_ns,footprint_bytes,resident_bytes,free_bytes,available_bytes,processes\n");
    mach_port_t host = mach_host_self();
    struct Sample initial = {0};
    if (!memory(host, &initial) || initial.available < reserve || ferror(log)) {
        fprintf(stderr, "guard refused startup: available=%llu reserve=%llu\n", initial.available, reserve);
        return 125;
    }

    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    signal(SIGHUP, stop);
    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr) || posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP) ||
        posix_spawnattr_setpgroup(&attr, 0)) return 2;
    pid_t pid;
    int err = posix_spawnp(&pid, argv[i], NULL, &attr, argv + i, environ);
    posix_spawnattr_destroy(&attr);
    if (err) { fprintf(stderr, "guard spawn: %s\n", strerror(err)); return 2; }

    int status = 0;
    Bytes peak = 0, low = initial.available, low_free = initial.free;
    const char *reason = NULL;
    fprintf(stderr, "guard pid=%d limit=%llu reserve=%llu\n", pid, limit, reserve);
    for (;;) {
        struct Sample s = {0};
        bool ok = read_group(pid, &s) && memory(host, &s);
        pid_t rc;
        do rc = waitpid(pid, &status, WNOHANG); while (rc < 0 && errno == EINTR);
        if (rc == pid) break;
        if (!ok || rc < 0) reason = "measurement failure";
        else {
            if (s.footprint > peak) peak = s.footprint;
            if (s.available < low) low = s.available;
            if (s.free < low_free) low_free = s.free;
            fprintf(log, "%llu,%llu,%llu,%llu,%llu,%d\n", (Bytes)clock_gettime_nsec_np(CLOCK_UPTIME_RAW),
                    s.footprint, s.resident, s.free, s.available, s.processes);
            if (s.footprint > limit) reason = "footprint";
            else if (s.available < reserve) reason = "available";
            else if (ferror(log)) reason = "log failure";
        }
        if (interrupted) reason = "interrupted";
        if (reason) {
            kill(-pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            break;
        }
        usleep(200000);
    }
    fprintf(stderr, "guard %s pid=%d peak_footprint=%llu min_available=%llu min_free=%llu\n",
            reason ? reason : "exit", pid, peak, low, low_free);
    if (fclose(log) || reason) return 125;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
