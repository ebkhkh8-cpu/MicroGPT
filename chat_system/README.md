# MicroGPT chat history

This folder contains the local chat-history engine for the MicroGPT interface.

## What it provides

- Create and switch between independent conversations
- Automatically persist messages in browser/WebView local storage
- Generate a chat title from the first user message
- Rename and delete conversations
- Export and import a JSON backup
- A `change` event after every update, so the interface can refresh its chat list

## Add it to the interface

The UI files belong in `/interface`. Import the module from the app entry point:

```js
import { ChatStore } from "../chat_system/chat-store.js";

const chatStore = new ChatStore();
let activeChatId = chatStore.listChats()[0]?.id ?? chatStore.createChat().id;

// Render the selector from chatStore.listChats().
// On chat selection: activeChatId = selectedId;
// Then render chatStore.getChat(activeChatId).messages.

chatStore.addMessage(activeChatId, { role: "user", content: userText });
chatStore.addMessage(activeChatId, { role: "assistant", content: assistantText });

chatStore.addEventListener("change", () => {
  // Re-render the chat list and active conversation.
});
```

Supported message roles: `user`, `assistant`, `system`.

## Important

This version saves data on the current browser/WebView device using `localStorage`.
It survives app restarts, but it does not automatically sync between different devices
or browser profiles. For cross-device sync, a backend/account database will be needed.

The engine is ready to connect, but the chat selector/sidebar must be wired into the
actual interface markup and styles. Keep the interface files in `/interface`.
