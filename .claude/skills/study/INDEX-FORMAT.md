# INDEX.md format

One `INDEX.md` per topic at `~/.cursor/study/topics/<slug>/INDEX.md`. It is the only durable file. Keep it to one or two screens.

## Template

```md
---
language: ru
slug: hexlet-llm-api-rag
sources:
  - title: LLM API и RAG в приложении
    url: https://ru.hexlet.io/courses/llm-api-rag
last_active: 2026-09-13
---

# hexlet-llm-api-rag

## Demonstrated

- Can explain why the FastAPI scaffold splits agent graph from HTTP.

## Stuck

- Unclear where retrieval is injected into the agent loop.

## Notes

- Course is Hexlet; user already reads the theory unit before asking.
```

## Fields

- **`language`**: Teaching language for this topic (`ru`, `en`, …). Set on first write from the materials' prose, or from the user's message if there is no source. After that, never change it, never ask to change it.
- **`slug`**: Same as the folder name. Course/source grain, not a single lesson.
- **`sources`**: The syllabus pointers. Add a source when a new material is used; do not fork a new topic because the language of a new doc differs.
- **`last_active`**: ISO date `YYYY-MM-DD`. Update only when the user actually studies this topic, not when a prune folds old files.

## Sections

- **Demonstrated**: Only what the user *showed* (restated correctly, applied in a sample, corrected a misconception). Coverage is not learning. One line per item.
- **Stuck**: Live gaps. Remove a line when it moves to Demonstrated.
- **Notes**: Optional, two lines max. Preferences, not a session dump.

## Folding stale sessions

When prune runs, merge into these sections only. Do not paste session prose into the index. Delete the session and cheat-sheet files afterward. Leave `last_active` unchanged.
