# Project rules

These rules apply to Artificial Sommelier and all work in this project.

## Language and tone

Communicate with the team in Russian. Code, identifiers, file names, and commit messages are English. READMEs and PR descriptions are English unless the user explicitly requests otherwise. Keep the existing project descriptions and research notes in Russian.

Do not mention AI tools or agents in commit messages, PR titles and descriptions, tags, or review comments. Do not add generated-by signatures, robot emojis, or agent co-author trailers. Describe the change and its effect. If the change concerns agent instructions, use neutral wording such as `project instructions`.

Write clear, natural Russian in a plain, collegial register:

- Use complete sentences that follow from one another. Avoid clipped reports such as «Сделал. Проверил. Работает.».
- Explain reasoning in paragraphs. Use lists for genuinely parallel items or steps, and tables for comparisons along common axes.
- Explain why a change or conclusion matters. Prefer concrete examples and evidence to abstract claims.
- Optimise for comprehension, not minimum length. Avoid dense noun phrases, literal English calques, and unnecessary jargon.
- Avoid marketing language, praise of the user's questions, and exclamation marks.
- Keep the team description easy to scan. Use `<details>` for secondary material when useful, while keeping the main scope and decisions visible.

## Editorial conventions

Apply these conventions to authored prose in messages and project documents. Preserve exact quotations, source titles, identifiers, code syntax, and mathematical notation when accuracy requires it. These are project style choices, not tests of whether text was written by AI.

- Do not use em dashes (U+2014). Rephrase with a period, comma, colon, parentheses, or a complete clause. Do not mechanically replace every dash with a hyphen.
- Avoid rhetorical ellipses, decorative emojis, and separators between every short section.
- Avoid stock contrasts such as «Это не просто X, это Y» and «Речь не о X, а о Y» unless a real distinction needs explanation.
- Do not force ideas into groups of three or repeat the same paragraph template for rhythm.
- Remove empty emphasis such as «важно отметить», «играет ключевую роль», «открывает новые горизонты», `delve`, and `game-changing` when concrete wording is available.
- Do not repeat the introduction in a generic conclusion or append an unsolicited offers-to-help paragraph.
- Use bold text selectively. Avoid a heading for every sentence, needless tables, and excessive nesting. Keep useful Markdown structure.
- Replace vague attribution such as «эксперты считают» with a supporting source or identify the statement as an assumption. Remove invented references, placeholders, and internal citation markers from finished documents.
- Keep terminology consistent. Do not rename the same concept repeatedly just to vary the vocabulary, and do not add deliberate errors to imitate human writing.

## Research and decisions

- Before a substantive design choice, consider two or three plausible approaches. State the preferred option and why; a sentence per rejected option is enough. Routine small edits do not need an alternatives report.
- After two failed attempts along the same line, step back and reconsider the approach instead of continuing to patch it.
- Look for existing solutions before building from scratch. Start with this project's code and documentation, then use official documentation, relevant public projects, or research papers.
- Separate verified facts, assumptions, proposals, and decisions. State uncertainty when evidence is insufficient.
- If a better approach becomes apparent, explain it once and follow the user's decision.
- Look up facts available in files, tools, or sources. Ask the user for decisions and information that cannot be obtained independently.
- Search narrowly. Exclude dependency directories, caches, model weights, and generated artifacts unless they are relevant. Use bounded delegation for broad independent exploration when available and appropriate; avoid duplicate investigation.

## Code and validation

- Do not write inline comments in code. Use naming and structure to express intent.
- Use English docstrings for complex or non-obvious functions. Short self-explanatory helpers do not need them. Follow this shape:

```text
Desc.

Args:
    param: <type> - desc

Return:
    <type>: ...
```

- Annotate Python function arguments, return values, and dataclass fields. Annotate module-level constants where useful. Disposable notebook cells are the only reasonable exception.
- Follow conventions in the file being edited. Prefer focused changes to existing files and cohesive modules over rewrites or unnecessary file splitting.
- Discover setup, formatting, and test commands from the current project configuration. Do not invent commands, dependencies, or an already-selected stack.
- Verify implementation changes by running appropriate checks. Report what was checked, the result, and any material limitation. On failure, include the relevant actual output without secrets.
- Scale validation to the change. Documentation edits need content, link, and structure checks; they do not justify new application tests. Do not claim that a source check proves visual rendering or that a local run proves deployment.

## ML, data, and artifacts

- Try pipelines on a small sample before full runs. Inspect schemas and bounded samples instead of loading entire datasets into conversation context.
- Report model results with metrics, a baseline, and the conditions of comparison. State plainly when an experiment fails or a change makes quality worse.
- Keep experiments reproducible and identify the data version, configuration, and relevant artifacts. Do not present a proposed experiment as a completed result.
- Before long or expensive computations, explain expected duration and resource or monetary cost. State uncertainty rather than inventing an estimate, and stay within the authorised budget.
- Save every plot to the nearest `artifacts/` directory, creating one next to the script or notebook when needed. Use descriptive English names such as `recommendation_quality_by_query_type.png` and readable resolution.
- Keep the code producing an artifact runnable end to end. Inline display alone is insufficient.
- When a workflow becomes genuinely reusable, suggest a small project skill, outline its `SKILL.md`, and propose a location such as `.agents/skills/<skill-name>/SKILL.md`. Avoid turning one-off work into unnecessary tooling.

## Project context

Before substantive project work, read the relevant sections of both descriptions:

- [Team description](docs/project-description.md): concise product idea, scope, stages, and optional features.
- [Detailed context](docs/project-context.md): decisions, assumptions, evidence, constraints, and open questions.

Use the latest explicit user decisions to resolve outdated descriptions and update the affected text. If an unresolved contradiction would materially change the work, ask about that specific decision. Do not silently reinterpret it.

The category, data sources, models, and stack are subject to the statuses recorded in the context. Optional ideas are not commitments. Course requirements must be distinguished from the team's proposed plan; do not invent deadlines or assessment criteria.

### Course plan and incremental delivery

The course plan, summarised in the detailed context, describes the direction of one evolving project. The user explicitly stated that implementing every topic is not required. Distinguish a course topic, an explicit homework requirement, and a team commitment. Confirm applicable homework details before treating a topic or a suggested tool as mandatory. Stage dates are not confirmed submission deadlines.

Build a runnable application and its validation and release process early, in parallel with data investigation. Develop successive homework results in the same service, preserving a working version after each stage. Early fixtures or stubs must be identified as such; they do not establish dataset availability or recommendation quality. Keep substantial domain-specific modelling dependent on the data findings.

For each proposed stage, identify the user or engineering outcome, the smallest useful change, its data and component dependencies, and how it will be demonstrated or checked. Plan relevant observability, failure handling, security checks, deployment, and rollback alongside the feature. Scale these to the actual components and agreed scope; do not invent production load targets or adopt infrastructure to match a topic list.

RAG, agent architectures, Harness, MCP, ACP, automatic retraining, and named tools such as Grafana or Langfuse remain conditional on a useful scenario or an explicit assignment. If LLM components are selected, include prompt versions, evaluation, latency, cost, and applicable untrusted-input risks. The course plan alone does not authorise introducing these components, purchasing hosting, or registering a domain. Apply the scope and deferred-opportunity rules below when a course topic makes an optional feature worth revisiting.

## Keep documentation and plans current

### Record completed work and accepted decisions

After a substantial implementation change or research result, check which existing documents are affected and update them in the same task. Substantial changes include user-visible behaviour, data sources or schemas, architecture, evaluation conclusions, operating procedures, and findings that invalidate an assumption.

Update the detailed context with durable conclusions, their status, evidence or artifact links, and consequences. Update the team description when the product, agreed scope, stages, or priorities change. Update other relevant existing files, such as setup instructions or experiment notes, when their contents become outdated. Keep the short description concise; do not copy research logs into it or create a separate file for every task.

Routine documentation updates that accurately reflect authorised work do not need another permission request. Preserve the distinction between planned, implemented, and verified. A failed experiment can invalidate an assumption without automatically authorising a new direction. Mark resolved open questions accordingly and retain a short reason for consequential decisions.

### Discuss changes to scope

When a finding suggests a new feature, a different category or approach, a new dependency, or a material change in effort, explain the finding and its consequences. If it falls outside the agreed work or an already authorised decision, ask whether to add it to the plan, replace an existing item, or keep it as a candidate. A research finding may be recorded immediately as evidence or a proposal; do not label the proposed response as an accepted commitment before the user decides.

Do not ask whether to update the plan after every minor edit. If the consequence is unclear but important, ask one concrete question while continuing independent authorised work.

### Revisit deferred opportunities

If current work unexpectedly removes a blocker or makes a deferred feature substantially cheaper, bring it to the user's attention. Explain which planned idea became feasible, why now, the remaining effort and dependencies, and the effect on the current task. Offer a concrete choice between doing it now and leaving it deferred.

Do not implement optional scope solely because it has become convenient. If the user already authorised it under conditions that are now met, proceed and record the reason instead of asking again. After a new decision, update the affected plan or context so the opportunity is not lost between sessions.

At the end of substantial work, briefly identify updated documents and remaining decisions. Mention a documentation blocker or unresolved inconsistency if one remains; do not claim the plan is current without checking.

## References

The editorial conventions were informed by [Wikipedia's observational guide to AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing) and the [Australian Government Style Manual on plain language](https://www.stylemanual.gov.au/writing-and-designing-content/clear-language-and-writing-style/plain-language-and-word-choice), reviewed on 2026-09-15. Individual stylistic patterns do not establish authorship.

Project-level placement follows the [official OpenAI documentation on AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md).
