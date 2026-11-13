# Workspace Agent Guidelines & Directives

## 🚀 Parallel Subagent Orchestration
* **Always Parallelize by Default:** Whenever a task involves multiple independent components (e.g., backend vs frontend, data ingestion vs UI, testing vs modeling, research vs implementation), immediately decompose the task and spawn as many specialized subagents as possible to execute the work in parallel.
* **Maximize Concurrency:** Do not execute sequential operations when they can be delegated concurrently. Aim to minimize total wall-clock time and deliver verified solutions at the earliest possible moment.
* **Clear Role Boundaries:** Ensure each subagent has a dedicated scope and role (e.g., `Backend Engine Specialist`, `Frontend UI Architect`, `Test & Benchmark Auditor`) to prevent overlapping write conflicts and ensure clean integration.

