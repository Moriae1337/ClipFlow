// Antigravity calls PreInvocation before each model request in a turn.
const { readFileSync } = require("node:fs");
const { spawnSync } = require("node:child_process");

function startTurn({ hookEventName, invocationNum, conversationId, rootConversationId = conversationId }) {
    if (hookEventName !== "PreInvocation" || invocationNum !== 0 ||
        typeof conversationId !== "string" || !conversationId || rootConversationId !== conversationId) {
        return;
    }
    const result = spawnSync("uv", ["run", "--no-sync", "clipflow", "antigravity-hook"], {
        input: JSON.stringify({ hookEventName, invocationNum, conversationId }),
        windowsHide: true,
    });
    if (result.status !== 0) {
        console.error("ClipFlow could not track this turn.");
    }
}

try {
    startTurn(JSON.parse(readFileSync(0, "utf8")));
} catch {
    // An optional reminder must never interrupt a request or log conversation data.
}
console.log("{}");
