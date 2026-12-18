---
name: study
description: >-
  Guides the user through a concept from their current learning materials
  (open lesson, notes, PDF) or as an independent tutor when they name a topic
  with no source. Teaching language matches the materials, then the topic log.
  Use when the user asks to study, walk through a lesson, quiz a concept,
  clarify an unclear part of a course, or study Hexlet or similar materials.
  Do not use for product implementation, multi-session curriculum workspaces
  (use teach), or grilling a plan.
argument-hint: "What should we study?"
---

# Study

Companion to **materials the user already has**. Not a curriculum workspace (that is `teach`). Not an implementation skill.

Vault: `~/.cursor/study/topics/<slug>/`. Never write study files into the current git repo.

## Session start

1. Run `python3 .claude/skills/study/scripts/list_stale_topics.py` from the repo root. For each printed slug, fold then delete (see **Expiry**). Do this before teaching. Do not mention it unless something was folded.
2. Ground in sources (see **Sources**).
3. Load `INDEX.md` for the topic if it exists. Teaching language is locked (see **Language**).
4. If this would be the first write for a topic, propose a course/source slug (not a lesson slug) and wait for confirm before creating the folder. Keep teaching in chat meanwhile.
5. **Opening move**
   - User already named the gap → answer that. No recap of the page.
   - `/study` / “study this” and no gap → ask what is unclear, in the teaching language. Do not recap the page.
6. Ask before any write to the current workspace. Default: chat only; tiny code samples in the transcript are allowed.

## Sources

When this skill is active:

- Prefer the user's question plus attached files.
- Then the focused browser tab if it is learning material (course lesson, docs, notes). Read it. It is the syllabus for this session, not a prompt to invent a parallel course.
- A learning tab open during ordinary coding is not a trigger. This skill must already be in play.

No source and a named concept → independent tutor for that concept.

## Language

Respond in the teaching language from the first reply.

| Situation | Teaching language |
| --- | --- |
| `INDEX.md` exists | Its `language` field. Always. Never ask to switch. |
| No index, materials present | Prose language of those materials. |
| No index, no materials | The user's latest message. If mixed, ask once, then lock. |

Do not translate API names, identifiers, or code. Quotes from a source stay in that source's wording; surrounding explanation stays in the teaching language.

## Teach

The user has usually already read the material. Job: unstick the unclear part.

- Short explanation of the gap, not the whole lesson.
- A simple sample when it helps (smallest that shows the idea).
- Check they can use it: restatement or a tiny apply. Check off **Demonstrated** only on evidence, not on “got it.”
- Grill / quiz only when they ask.
- Do not dump a recap they did not ask for.
- Do not implement product features unless they explicitly ask to do it in the repo this session.

## Vault layout

```
~/.cursor/study/topics/<slug>/
  INDEX.md
  sessions/YYYY-MM-DD.md
  cheatsheets/          ← only if the user asks for a cheat-sheet
```

Index format: [INDEX-FORMAT.md](INDEX-FORMAT.md). Create directories lazily.

**Topic grain** is the course or source (`hexlet-llm-api-rag`), not a lesson. Derive from the course URL or title; confirm once.

**End of a studying turn** (this topic, not a prune):

- Update `last_active` to today.
- Append a short `sessions/YYYY-MM-DD.md`: what was asked, what was clarified, evidence or remaining stuck point.
- Update INDEX **Demonstrated** / **Stuck** when those actually changed.
- Write a cheat-sheet file only on request.

## Expiry

TTL is `SESSION_TTL_DAYS` in `scripts/list_stale_topics.py`. Do not hardcode a different number.

For each stale slug the script prints:

1. Read `INDEX.md` plus remaining session and cheat-sheet files.
2. Fold into INDEX: only new **Stuck** / **Demonstrated** lines, keep the index tiny.
3. Delete files under `sessions/` and `cheatsheets/`.
4. Leave `last_active` unchanged. Never delete `INDEX.md`.

No calendar job. This scan on session start is the whole expiry path.

## Out of scope

- `MISSION.md`, HTML lessons, `learning-records/` in the current repo → `teach`
- Stress-testing a plan → `grilling`
- Writing product code without an explicit ask this session
