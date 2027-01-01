# App Bridge API — initial development slice

The existing inference HTTP API remains unchanged. This branch adds an in-process,
read-only route handler in the native application. It has no listener or public
network endpoint yet. The app is the source of truth for live sessions, using its
existing ChatStore for persistence.

## Initial route contract

All routes require explicit application-level chat-read authorization.

| Method | Path | Returns |
| --- | --- | --- |
| GET | /app/v1/capabilities | API version and implemented capabilities |
| GET | /app/v1/chats | Persistent chat summaries (IDs, titles, dates, agent/group IDs) |
| GET | /app/v1/chats/{uuid} | Summary and user/assistant text transcript |

Dates are ISO 8601. Unknown routes and IDs return 404; unauthorized access
returns 401; non-GET methods return 405. Temporary task-run and external-bridge
sessions are excluded. Agent tool summary rows are excluded. There are no raw tool results, system prompts, reasoning
fields, attachment paths or filesystem metadata in the explicit response schema.
Chat titles and message text may themselves contain private information.

## Transport and next steps

- Keep application data access disabled until a separately authenticated transport
  is implemented. An inference API key must not automatically grant chat access.
- Start with a loopback-only transport and explicit opt-in, then design remote
  access with scoped and revocable permissions, origin checks, request limits,
  encrypted transport where appropriate and no secret logging.
- Reuse ChatTurnEngine and normal turn resolution for sending messages and
  executing tools. Do not mount or forward TestServer's test-only endpoints.
- Extend read/write operations, media references and streaming after tests on a
  real macOS build. No new tool executor or agent implementation is needed.

## Verification

Run the new AppBridgeAPITests with the existing Swift app test harness
(`bash app/test.sh`) on macOS, then the regular app build (`bash app/build.sh`).
The initial source change is not a deployable network API; do not enable remote
access based on this contract alone.
