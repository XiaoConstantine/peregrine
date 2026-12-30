#import <Foundation/Foundation.h>

// The Qwen tokenizer.json pre-tokenizer: optional NFC (Qwen3.5 has it,
// Qwen4 does not), then Split (Isolated) with Unicode classes. Foundation
// ranges are UTF-16; hand Zig the actual UTF-8 bytes, including any NULs.
bool prg_split_unicode(const uint16_t *text, size_t len, bool nfc, bool glimmer, void *context,
                       bool (*emit)(void *, const uint8_t *, size_t)) {
    @autoreleasepool {
        static NSRegularExpression *qwen, *muse;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            qwen = [[NSRegularExpression alloc] initWithPattern:
                @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                options:0 error:NULL];
            // Muse Glimmer 1.5 tokenizer.json, Split(Isolated).
            muse = [[NSRegularExpression alloc] initWithPattern:
                @"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                options:0 error:NULL];
        });
        NSRegularExpression *split = glimmer ? muse : qwen;
        NSString *raw = [NSString stringWithCharacters:text length:len];
        NSString *s = nfc ? [raw precomposedStringWithCanonicalMapping] : raw;
        // BPE consumes each match synchronously. Reuse the UTF-8 buffer
        // instead of allocating a substring and NSData per word.
        NSMutableData *bytes = [NSMutableData dataWithLength:256];
        __block NSUInteger end = 0;
        [split enumerateMatchesInString:s options:0 range:NSMakeRange(0, s.length)
            usingBlock:^(NSTextCheckingResult *match, NSMatchingFlags flags, BOOL *stop) {
                @autoreleasepool {
                    NSRange range = match.range;
                    // A UTF-16 code unit needs at most three UTF-8 bytes.
                    if (bytes.length < 3 * range.length) bytes.length = 3 * range.length;
                    NSUInteger used;
                    NSRange rest;
                    if (range.location != end || ![s getBytes:bytes.mutableBytes maxLength:bytes.length
                            usedLength:&used encoding:NSUTF8StringEncoding options:0 range:range remainingRange:&rest] ||
                        rest.length || !emit(context, bytes.bytes, used)) {
                        *stop = YES;
                        return;
                    }
                    end = NSMaxRange(range);
                }
            }];
        return end == s.length;
    }
}

// Same local calendar as strftime_now in the checkpoint chat template.
bool prg_local_date(char buf[11]) {
    time_t now = time(NULL);
    struct tm calendar;
    return localtime_r(&now, &calendar) && strftime(buf, 11, "%Y-%m-%d", &calendar) == 10;
}
