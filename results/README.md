# Experimental results

[Project repository](https://github.com/sameer260-debug/Raindrop-Rain-Streak-Removal)

- `tables/`: original Test A/B tables and consolidated cross-dataset results, statistics and runtimes. Consolidated tables are transcribed from reported notebook results, not fresh inference.
- `figures/`: saved Test A/B experimental figures.
- `logs/`: saved Test A/B evidence; earlier status logs are historical.
- `checkpoints/`: original download links.
- [Nighttime evidence](https://github.com/sameer260-debug/Raindrop-Rain-Streak-Removal/tree/main/results/nighttime) and [Rain100H evidence](https://github.com/sameer260-debug/Raindrop-Rain-Streak-Removal/tree/main/results/rainstreak): retain the already uploaded folders or merge the original experiment ZIPs locally. These raw evidence folders were not available in this package.

Seed 42; NVIDIA Tesla T4. Detection metrics use clean-image YOLO predictions as proxy references, not human labels. Filtered Test B is a subset of full Test B. Rain100H is synthetic; exact download mirror unverified. `bash run_all.sh` reproduces Test A only.
