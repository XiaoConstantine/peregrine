// Registered only for the Pi process launched by "peregrine pi". Use the
// server's actual context and output caps, even for a custom --max-context.
export default function (pi) {
  const { baseUrl, ...model } = JSON.parse(process.env.PEREGRINE_PI_MODEL);
  const glimmer = model.id.startsWith("muse-glimmer-");
  pi.registerProvider("peregrine-local", {
    name: "Peregrine",
    baseUrl,
    api: "openai-completions",
    apiKey: "local",
    authHeader: false,
    models: [{
      ...model,
      reasoning: true,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      compat: {
        supportsStore: false,
        supportsDeveloperRole: false,
        supportsReasoningEffort: glimmer,
        supportsUsageInStreaming: true,
        thinkingFormat: glimmer ? "openai" : "qwen",
        maxTokensField: "max_tokens",
      },
    }],
  });
}
