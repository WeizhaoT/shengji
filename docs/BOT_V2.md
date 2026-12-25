# Update Shengji to bot v2

The AI runs in the **game server**. Your existing Firefox container or test-mode browser just occupies a seat and sends requests. There is no model download or new Python dependency. Keep your existing Caddy configuration, DNS, network and bot URL.

These steps assume a standalone Compose project in `~/poker-shengji`, a Git checkout in `src/`, and a service named `shengji`. Run the server commands in the same SSH session. Stop on errors. The build can run while people play. **Replacing the game container clears the table, in-memory levels and temporary game logs.** Schedule the switch for an empty table.

## 1. Publish from your Mac

From your local `shengji` checkout on `bot_dev`, review and commit the changes, then push the branch yourself. Include `advanced_ai.py`, `server.py`, **all five** Python files in `shengji_bot/`, `benchmark_shengji.py`, the five `test_sj_*.py` files and this guide. A commit using only `git commit -a` would miss new files.

```bash
git status --short --branch
git diff --check
git add advanced_ai.py server.py shengji_bot/ benchmark_shengji.py test_sj_*.py docs/BOT_V2.md
git diff --cached --stat
git diff --cached --check
```

After review, commit and push using your preferred Git client, or run these commands yourself.

```bash
git commit -m "Add Shengji bot v2 with constrained sampling, legal follows and endgame search"
git push -u origin bot_dev
git rev-parse HEAD
```

Copy that last commit ID. The server can use `bot_dev` directly. If you merge to `main` first, use `main` and its merged commit ID in step 2.

## 2. Select the new revision on the VPS

```bash
cd ~/poker-shengji
sudo docker compose ps
sudo docker compose --profile bots ps
git -C src status --short
git -C src rev-parse HEAD
```

Save the old commit ID for rollback. Note how many `bot` containers are running, if any. If Git lists local changes, preserve them and resolve them before switching. The existing server uses a detached checkout, so fetch the branch explicitly.

```bash
git -C src fetch origin bot_dev
git -C src rev-parse FETCH_HEAD
git -C src diff --stat HEAD FETCH_HEAD
```

Verify that `FETCH_HEAD` matches the commit you intended to publish, then switch.

```bash
git -C src switch --detach FETCH_HEAD
git -C src ls-files shengji_bot
```

Expect `__init__.py`, `belief.py`, `moves.py`, `policy.py` and `search.py`. The running container still uses its original image.

## 3. Update the build files once with Vim

These files are in **`~/poker-shengji`**, alongside `src/`. Edit the active files in that directory. Leave the old template under `shengji-deploy/` alone. In Vim, press `i` to edit, then Esc and `:wq` to save.

**`vim .dockerignore`** — append the following lines after the existing exclusions and exceptions. Keep all existing lines.

```text
!src/shengji_bot/
!src/shengji_bot/*.py
src/shengji_bot/__pycache__/
```

**`vim Dockerfile`** — insert the following line immediately after `COPY src/static/ ./static/` and before `USER 10001:10001`. Keep the existing line that copies `src/shengji_ai.py` because both versions use it.

```dockerfile
COPY src/shengji_bot/ ./shengji_bot/
```

**`vim compose.yaml`** — under `services` → `shengji`, add `environment` at the same indentation as `build`. If that section already exists, add only the variable to it. The following excerpt shows placement. Preserve the rest of your file, including the network and any `bot` service.

```yaml
services:
  shengji:
    build:
      context: .
    environment:
      SHENGJI_BOT_VERSION: "v2"
```

The server defaults to v2. Keeping the variable explicit gives you a one-line switch back to v1.

## 4. Build and check before replacing the game

```bash
sudo docker compose config --quiet
sudo docker compose build shengji
sudo docker compose run --rm --no-deps -T shengji python -c 'import server, shengji_bot; assert server.ai_sj_play is shengji_bot.ai_sj_play; print(server.SHENGJI_BOT_VERSION)'
```

Expect `v2`. The check starts a temporary container and imports the game without occupying the live port. If you see `No module named shengji_bot` or a failed `COPY`, check the five source files and the two build file edits before proceeding. Do not stop the running game to troubleshoot a failed build.

## 5. Switch between games

If you run browser bots, close their test-mode tabs. If you run the optional `bot` Compose service, stop those seats with the command below. Skip it if the service is absent.

```bash
sudo docker compose --profile bots stop bot
```

Check the old table from inside the game container. Health stays private behind Caddy.

```bash
sudo docker compose exec -T shengji python -c 'import json,urllib.request; h=json.load(urllib.request.urlopen("http://127.0.0.1:23366/health",timeout=3)); print(h["phase"],h["seated"],h["connections"])'
```

When the human players have left, replace only the game service. You may need to wait for disconnected seats to expire.

```bash
sudo docker compose up -d --no-deps --no-build --wait --wait-timeout 120 shengji
sudo docker compose ps
sudo docker compose logs --tail=30 shengji
sudo docker compose exec -T shengji python -c 'import json,urllib.request; h=json.load(urllib.request.urlopen("http://127.0.0.1:23366/health",timeout=3)); print(h["status"],h["gameType"],h["botVersion"],h["phase"])'
```

Expect a healthy service and `ok shengji v2` followed by the table phase. If startup fails, inspect the game service logs and use the rollback instructions below.

## 6. Restore the same bot seats and play a hand

If you previously had one Firefox bot, use the command below. Replace `1` with your previous number of bot seats. There is no need to rebuild Firefox.

```bash
sudo docker compose --profile bots up -d --no-deps --no-build --scale bot=1 bot
sudo docker compose --profile bots ps
```

If you use a browser for the bot instead, reopen [the test player](https://shengji.domain.my/?test=1&latency=1200) in its own browser profile. Use a separate profile for each bot. Open [the game](https://shengji.domain.my/) normally for human players. With four seats occupied, check that the bots declare or pass, bury if dealing, and play through a complete trick. The game must advance to the next lead.

## Rollback

**Switch the AI only.** Between games stop bot seats as in step 5. In `vim compose.yaml`, change `SHENGJI_BOT_VERSION` to `"v1"`. Run the following commands. A plain `restart` will not apply a changed environment.

```bash
sudo docker compose config --quiet
sudo docker compose up -d --no-deps --no-build --wait --wait-timeout 120 shengji
```

Repeat the health check in step 5 and look for `v1`. Restore the previous seats. This keeps the server fixes and selects the original decision code. To return to v2, reverse the variable change and repeat.

**Restore the entire old release.** If the new server itself fails, use `git -C src switch --detach OLD_COMMIT_ID` with the saved ID from step 2. If that revision predates the package, remove the new `COPY` line in `vim Dockerfile`, the three added lines in `vim .dockerignore` and the new variable in `vim compose.yaml`. Remove an empty `environment` section if you added it. Rebuild with `sudo docker compose build shengji`, then rerun the `up` command above. Use the first health check in step 5 because the old release has no `botVersion` field. Restore seats as in step 6.

## Local checks for future changes

In a Python environment with the repository requirements installed, run the following from the repository root.

```bash
python3 -m unittest discover -p 'test_sj*.py'
python3 benchmark_shengji.py --deals 4 --seed 42 --iterations 4
```

For a longer comparison use `python3 benchmark_shengji.py --deals 100 --seed 1000 --iterations 24`. Each pair plays the same shuffle twice with partnerships exchanged. Add `--decks 1` for the single-deck variant. Replacing `--iterations 24` with `--seconds 1.6` gives each version the same nominal time per decision and can take several hours. Run these offline. The comparison reports signed level changes, next-dealer share, rejected actions and decision times. Calls in this benchmark happen synchronously during dealing. Browser and network delays are excluded.
