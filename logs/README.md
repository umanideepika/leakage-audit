# Logs

Run logs and stdout captures, organised by experiment ID:

```
logs/
└── <experiment-id>/
    └── <run-timestamp>/
        ├── stdout.log
        ├── train.log
        └── env.txt        # package versions, hardware, git commit hash
```

## Rules

1. **Not committed to git.** The directory structure is tracked via `.gitkeep`;
   the contents are not.
2. **Logs are evidence, not results.** Numbers cited in the paper come from
   `outputs/*/metrics/`, never from grepping a log file.
3. **Capture the environment.** Every run writes `env.txt` with the git commit
   hash, seed, dependency versions, and hardware. When a result cannot be
   reproduced later, this file is usually the reason why.
4. **Keep failures.** Logs from crashed or abandoned runs are the most useful ones
   to still have three months later.
5. Prune by age, not by hand — logs older than the current paper revision can be
   deleted wholesale.
