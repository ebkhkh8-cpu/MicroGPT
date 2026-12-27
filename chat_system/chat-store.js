/**
 * MicroGPT chat persistence (browser / WebView).
 * Stores conversations locally in localStorage. No server required.
 *
 * Usage:
 *   import { ChatStore } from "./chat_system/chat-store.js";
 *   const chats = new ChatStore();
 *   const chat = chats.createChat();
 *   chats.addMessage(chat.id, { role: "user", content: "Hello" });
 */
const STORAGE_KEY = "microgpt.chatHistory.v1";

function makeId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return "chat-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
}

function normalizeMessage(message) {
  if (!message || typeof message !== "object") throw new TypeError("Message must be an object");
  const role = String(message.role || "user");
  if (!["user", "assistant", "system"].includes(role)) throw new TypeError("Unsupported message role");
  return {
    id: String(message.id || makeId()),
    role,
    content: String(message.content ?? ""),
    createdAt: Number(message.createdAt) || Date.now(),
    ...(message.attachments ? { attachments: message.attachments } : {})
  };
}

export class ChatStore extends EventTarget {
  constructor(storage = globalThis.localStorage) {
    super();
    this.storage = storage;
    this.chats = this.#load();
  }

  #load() {
    try {
      const parsed = JSON.parse(this.storage?.getItem(STORAGE_KEY) || "[]");
      if (!Array.isArray(parsed)) return [];
      return parsed.filter(c => c && typeof c.id === "string" && Array.isArray(c.messages));
    } catch {
      return [];
    }
  }

  #save() {
    if (!this.storage) throw new Error("Local storage is unavailable");
    this.storage.setItem(STORAGE_KEY, JSON.stringify(this.chats));
    this.dispatchEvent(new Event("change"));
  }

  listChats() {
    return [...this.chats]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .map(c => ({ ...c, messages: [...c.messages] }));
  }

  getChat(id) {
    const chat = this.chats.find(c => c.id === id);
    return chat ? { ...chat, messages: [...chat.messages] } : null;
  }

  createChat(title = "Новый чат") {
    const now = Date.now();
    const chat = { id: makeId(), title, createdAt: now, updatedAt: now, messages: [] };
    this.chats.push(chat);
    this.#save();
    return this.getChat(chat.id);
  }

  addMessage(chatId, message) {
    const chat = this.chats.find(c => c.id === chatId);
    if (!chat) throw new Error("Chat not found: " + chatId);
    const item = normalizeMessage(message);
    chat.messages.push(item);
    if (chat.title === "Новый чат" && item.role === "user" && item.content.trim()) {
      chat.title = item.content.trim().replace(/\s+/g, " ").slice(0, 48);
    }
    chat.updatedAt = Date.now();
    this.#save();
    return item;
  }

  renameChat(chatId, title) {
    const chat = this.chats.find(c => c.id === chatId);
    if (!chat) return false;
    const clean = String(title || "").trim().slice(0, 80);
    if (!clean) return false;
    chat.title = clean;
    chat.updatedAt = Date.now();
    this.#save();
    return true;
  }

  deleteChat(chatId) {
    const before = this.chats.length;
    this.chats = this.chats.filter(c => c.id !== chatId);
    if (this.chats.length !== before) this.#save();
    return this.chats.length !== before;
  }

  clearAll() {
    this.chats = [];
    this.#save();
  }

  exportJSON() {
    return JSON.stringify({ version: 1, chats: this.listChats() }, null, 2);
  }

  importJSON(json, { replace = false } = {}) {
    const data = JSON.parse(json);
    if (data?.version !== 1 || !Array.isArray(data.chats)) {
      throw new Error("Unsupported chat backup format");
    }
    const imported = data.chats.map(c => ({
      id: String(c.id || makeId()),
      title: String(c.title || "Импортированный чат"),
      createdAt: Number(c.createdAt) || Date.now(),
      updatedAt: Number(c.updatedAt) || Date.now(),
      messages: (Array.isArray(c.messages) ? c.messages : []).map(normalizeMessage)
    }));
    this.chats = replace ? imported : [...this.chats, ...imported];
    this.#save();
    return imported.length;
  }
}

export const CHAT_HISTORY_STORAGE_KEY = STORAGE_KEY;
