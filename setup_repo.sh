#!/usr/bin/env bash
# Run once from the root of your cloned repo, with the other files in the same folder:
#   bash setup_repo.sh
set -e

mkdir -p data/raw data/processed data/eval notebooks src api docker dashboard docs
touch data/raw/.gitkeep data/processed/.gitkeep data/eval/.gitkeep
touch src/__init__.py api/__init__.py dashboard/__init__.py

[ -f interfaces.py ] && mv interfaces.py src/interfaces.py
[ -f TASKS.md ] && mv TASKS.md docs/TASKS.md

git add .
git commit -m "Project scaffold: structure, contracts, tasks"
echo "Done. Now: git push origin main, then create a branch per member."
