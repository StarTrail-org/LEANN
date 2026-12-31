## 2026-12-25: ChatGPT exports load in `leann index-chatgpt` and `apps.chatgpt_rag`

- An official export keeps its conversations as JSON in a script inside `chat.html`, but the reader
  only looked at the page's HTML elements. Every export was indexed as one document holding nothing
  but the page title, "ChatGPT Data Export".
- The reader now decodes that JSON into one document per conversation, with roles, titles and
  dates. As in the browser, only the current branch of an edited conversation is used. Tool calls
  and tool output are left out.
