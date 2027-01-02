#!/usr/bin/env node
const [command, ...args] = process.argv.slice(2);
if (command === "mcp" && args.length < 2 && !args[0]?.startsWith("-")) {
  const { serve } = await import("./mcp.mjs");
  await serve(args[0]);
  process.exit(0);
}
console.error(`judith mcp [MODEL]    lets AI assistants ask Judith (MCP over standard input and output)

MODEL is a lite model: arxhr007/judith-v2-lite (default), arxhr007/judith-ml-v2-lite for other languages, or a folder.
To use Judith in a program: import { load } from "judith". Guide: https://github.com/arxhr007/judith/tree/main/js`);
process.exit(command === undefined || ["-h", "--help", "help"].includes(command) ? 0 : 2);
