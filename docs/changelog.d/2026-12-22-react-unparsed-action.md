## 2026-12-22: Retry when the ReAct agent cannot read an action

- `leann react` returned the model's reasoning ("Thought: I should look up ...") as the final
  answer, without searching, when a tool call was not in the exact `leann_search("query")`
  form, e.g. `leann_search(query="...")` or a query without quotes.
- The agent now tells the model which formats it can read and continues with the next
  iteration.
