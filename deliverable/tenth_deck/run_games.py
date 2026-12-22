"""
Play the games for the tenth deck, or replay old decks to check the engine.

Uses sabberstone_simulator.py, sim_rich.py and decks_v2.py from the folder above without any change: the same
agents, search (depth 10, width 14), opponents and log format as log_v2. New here: several CPU cores, fixed seeds,
and a watchdog for games that hang.

    python run_games.py tenth                 5 styles x 45 opponents x 20 games = 4,500 games with AnyfinPaladin
    python run_games.py check                 the 9 old decks, 5 styles x 45 opponents x 2 games = 4,050 games
    python run_games.py tenth --test          25 games, in its own folder, to see that everything works

Options: --jobs N (default: half of the CPU threads), --minutes M (stop cleanly after M minutes), --out FOLDER.

Safe to stop at any time (Ctrl+C, or closing the window) and to start again with the same command: every finished
game is one file, written in one step, and finished games are skipped. If a game fails with an engine error it is
played again with the next seed, up to 5 times, and the error is written to errors.csv.
The seed does not fix a game completely: part of the randomness inside SabberStone does not use it.

Output: OUT/<style>_<deck>/game_NNN_....jsonl, one file per game, and OUT/errors.csv.
Setup: see README.md in this folder.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import queue
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STYLES = ["aggro", "control", "fatigue", "midrange", "ramp"]
OLD_DECKS = ["MiraclePirateRogue", "ZooDiscardWarlock", "RenoKazakusDragonPriest", "MidrangeSecretHunter", "MidrangeBuffPaladin",
             "MurlocDruid", "MidrangeJadeShaman", "AggroPirateWarrior", "RenoKazakusMage"]
TENTH = "AnyfinPaladin"
# Mryagut's Anyfin Murloc Paladin (January 2017, Season 34)
# https://www.hearthstonetopdecks.com/decks/mryaguts-anyfin-murloc-paladin-january-2017-season-34/
TENTH_LIST = (["Forbidden Healing", "Wickerflame Burnbristle", "Ragnaros, Lightlord", "Mistress of Mixtures", "Barnes",
               "Finja, the Flying Star"]
              + 2 * ["Equality", "Aldor Peacekeeper", "Consecration", "Ivory Knight", "Truesilver Champion", "Solemn Vigil",
                     "Anyfin Can Happen", "Bluegill Warrior", "Doomsayer", "Wild Pyromancer", "Acolyte of Pain", "Murloc Warleader"])
ATTEMPTS = 5
HANG = 900            # seconds without an answer before a game is stopped


def path_of(out, job):
    style, deck, opp, opp_deck, i = job
    return os.path.join(out, f"{style}_{deck}", f"game_{i:03d}_{style}-{deck}_vs_{opp}-{opp_deck}.jsonl")


def seed_of(job, attempt):
    """-> (48-bit engine seed, start player), fixed by the name of the game."""
    h = hashlib.sha256("|".join(map(str, (*job, attempt))).encode()).digest()
    return int.from_bytes(h[:6], "big"), 1 + h[6] % 2


def load_engine():
    if os.name != "nt" and "PYTHONNET_RUNTIME" not in os.environ:      # Windows uses its built-in .NET Framework
        os.environ["PYTHONNET_RUNTIME"] = "coreclr"
        os.environ["PYTHONNET_CORECLR_RUNTIME_CONFIG"] = os.path.join(HERE, "runtimeconfig.json")
    sys.path.insert(0, ROOT)
    import sabberstone_simulator as sim
    import decks_v2
    import sim_rich
    from SabberStoneCore.Enums import CardClass
    from SabberStoneCore.Model import Cards
    sim.SEARCH_MAX_DEPTH, sim.SEARCH_MAX_WIDTH, sim.SHUFFLE = 10, 14, True            # as in run_batch_matrix_v2.py
    sim.DECKS[TENTH] = (TENTH, CardClass.PALADIN)
    decks_v2.DECK_LISTS[TENTH] = TENTH_LIST
    for name in TENTH_LIST:
        card = Cards.FromName(name)
        if card is None or not card.Implemented:
            raise SystemExit(f"card not supported by this SabberStone copy: {name}")
    if len(TENTH_LIST) != 30:
        raise SystemExit("the deck must have 30 cards")
    return sim_rich


def worker(jobs, answers, out):
    if os.name == "nt":                                                 # low priority: the laptop stays usable
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    sim_rich = load_engine()
    while True:
        item = jobs.get()
        if item is None:
            return
        job, attempt = item
        style, deck, opp, opp_deck, i = job
        seed, start = seed_of(job, attempt)
        answers.put(("start", os.getpid(), job, attempt, ""))
        try:
            _, rec, secs = sim_rich.simulate_game_rich(style, deck, opp, opp_deck, start, seed=seed, game_index=i)
            if rec[-1].get("type") != "game_end" or rec[-1]["winner"] not in ("P1", "P2", "DRAW"):
                raise RuntimeError("the game did not end")
            p = path_of(out, job)
            with open(p + ".tmp", "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rec)
            os.replace(p + ".tmp", p)
            answers.put(("ok", os.getpid(), job, attempt, secs))
        except Exception as exc:                                        # noqa: BLE001
            answers.put(("error", os.getpid(), job, attempt, " | ".join(str(exc).split("\n")[:2])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["tenth", "check"])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--decks", nargs="+", choices=OLD_DECKS, default=OLD_DECKS, help="check: only these decks")
    ap.add_argument("--first", type=int, default=1, help="first game number (another number means other seeds)")
    a = ap.parse_args()
    out = os.path.abspath(a.out or os.path.join(HERE, "logs", a.what + ("_test" if a.test else "")))
    decks, games = ([TENTH], 20) if a.what == "tenth" else (a.decks, 2)
    # game number first, so that a run that is stopped early still has every style and opponent
    todo = [(s, d, o, od, i) for i in range(a.first, a.first + games) for od in OLD_DECKS for o in STYLES for d in decks for s in STYLES]
    if a.test:
        todo = todo[:25]
    total = len(todo)
    for s in STYLES:
        for d in decks:
            os.makedirs(os.path.join(out, f"{s}_{d}"), exist_ok=True)
    todo = [j for j in todo if not os.path.exists(path_of(out, j))]
    print(f"{a.what}: {total} games, {total - len(todo)} already done, {a.jobs} at a time\nlogs: {out}", flush=True)
    if not todo:
        return print("Nothing left to do.")

    ctx = mp.get_context("spawn")
    answers, jobs = ctx.Queue(), ctx.Queue()
    crew = {}

    def hire():
        p = ctx.Process(target=worker, args=(jobs, answers, out), daemon=True)
        p.start()
        crew[p.pid] = [p, None, time.time()]                            # process, its game, since when

    for _ in range(min(a.jobs, len(todo))):
        hire()
    t0 = shown = time.time()
    left, waiting, played, errors, lost = len(todo), iter(todo), 0, 0, []
    err_path = os.path.join(out, "errors.csv")
    new_file = not os.path.exists(err_path)
    err = open(err_path, "a", newline="", encoding="utf-8")
    log = csv.writer(err)
    if new_file:
        log.writerow(["style", "deck", "opp_style", "opp_deck", "game", "attempt", "error"])
    for _, j in zip(range(2 * a.jobs), waiting):              # range first, or zip drops one game
        jobs.put((j, 1))

    def failed(job, attempt, why):
        nonlocal errors, left
        errors += 1
        log.writerow([*job, attempt, why])
        err.flush()
        if attempt < ATTEMPTS:
            jobs.put((job, attempt + 1))
        else:
            lost.append(job)
            left -= 1

    crashes = 0
    try:
        while left:
            try:
                kind, pid, job, attempt, info = answers.get(timeout=5)
            except queue.Empty:
                kind = None
            if kind == "start" and pid in crew:
                crew[pid][1:] = [(job, attempt), time.time()]
            elif kind in ("ok", "error"):
                if pid in crew:
                    crew[pid][1:] = [None, time.time()]
                if kind == "ok":
                    played, left = played + 1, left - 1
                    nxt = next(waiting, None)
                    if nxt:
                        jobs.put((nxt, 1))
                else:
                    failed(job, attempt, info)
                    if attempt == ATTEMPTS and (nxt := next(waiting, None)):
                        jobs.put((nxt, 1))
            for pid, (p, game, since) in list(crew.items()):            # a worker that died or hangs
                hung = game and time.time() - since > HANG
                if hung or not p.is_alive():
                    p.kill()
                    del crew[pid]
                    crashes += 1
                    if crashes > 50:
                        raise SystemExit("The engine keeps stopping. See the messages above.")
                    if game:
                        failed(*game, "stopped: no answer for 15 minutes" if hung else "the process stopped")
                        if game[1] == ATTEMPTS and (nxt := next(waiting, None)):
                            jobs.put((nxt, 1))
                    hire()
            now = time.time()
            if now - shown > 30 or not left:
                shown, done = now, total - left
                eta = (now - t0) / max(played, 1) * left / 60
                print(f"{time.strftime('%H:%M:%S')}  {done:5d}/{total}  {100 * done / total:3.0f}%  errors {errors}  "
                      f"about {eta:.0f} min left", flush=True)
            if a.minutes and now - t0 > 60 * a.minutes:
                print("Time is up. Start the same command again to go on.")
                break
    except KeyboardInterrupt:
        print("Stopped. Start the same command again to go on.")
    finally:
        for p, _, _ in crew.values():
            p.kill()
        err.close()
    if not left:
        print(f"DONE. {total - len(lost)} games, {errors} engine errors, {len(lost)} games could not be played, "
              f"{(time.time() - t0) / 60:.0f} min.")


if __name__ == "__main__":
    main()
