# Plan for the tenth deck

Written on 2026-12-22 (UTC), before any game with the new deck was played. Any later change is listed at the end with its date and reason.

## Why

All choices of the method were made on the same nine decks. This deck was not used for any of them. The test asks whether the final method also works on it, with nothing changed.

## The engine is a new copy, so it is checked first

The first 40,492 games were made on a lab computer that can no longer be used. The exact SabberStone version is not known. The new games use the public copy `ADockhorn/HearthstoneAICompetition`, commit c73d7a732279f78e1c22ce87fd1ec7e79c2f1c41 (June 29, 2020), with no source file changed. It is built as a library with the five scoring agents, the search and the deck lists. The Python files that play and log the games are the original ones from the repo, unchanged.

**Engine check.** Play the nine old decks again: 5 styles x 45 opponents (5 agents x 9 decks) x 2 games = 90 games for each style and deck, 4,050 in total. Compare the 32 features with the stored games.

The new copy counts as close enough if all three hold:

1. **Old and new games cannot be told apart.** A classifier (gradient boosting, 5-fold) that sees the 32 features scaled inside each style and deck cell of the old games gets AUC 0.55 or less. The old side is a random sample of the same size, with the same style, deck and opponents. No difference gives 0.50.
2. **No feature moved.** For each feature, the mean difference over the 45 cells, in SDs of the old games, is at most 0.10.
3. **The method reads the new games as well as the old ones.** The main test (family held out, 10 games per player, trained on old games only) is run with the new games of the held-out decks, and with old samples of the same size. The two accuracies differ by at most 0.03.

If one fails, the tenth deck is not a fair test of the method, and we say so.

## The deck

**Mryagut's Anyfin Murloc Paladin (January 2017, Season 34)**, published January 12, 2017:
https://www.hearthstonetopdecks.com/decks/mryaguts-anyfin-murloc-paladin-january-2017-season-34/

| Copies | Cards |
|---|---|
| 2 | Equality, Aldor Peacekeeper, Consecration, Ivory Knight, Truesilver Champion, Solemn Vigil, Anyfin Can Happen, Bluegill Warrior, Doomsayer, Wild Pyromancer, Acolyte of Pain, Murloc Warleader |
| 1 | Forbidden Healing, Wickerflame Burnbristle, Ragnaros Lightlord, Mistress of Mixtures, Barnes, Finja the Flying Star |

How it was picked (no game was played and no score was seen):

1. Same website and same months as the nine decks that come with SabberStone.
2. A type that led its class in the vS Data Reaper Report #33 (January 12, 2017, https://www.vicioussyndicate.com/?p=6150) and that the nine decks do not cover. This gives Aggro Shaman, Reno Warlock, Jade Druid and Anyfin Paladin. Priest was left out because the report names no clear leader.
3. Every card must be marked as implemented in SabberStone. This removes Reno Warlock (Dark Peddler) and Jade Druid (Wrath, Nourish, Ancient of War).
4. Of the rest, the deck that shares the fewest cards with the nine decks, because that is the hardest new deck. Mean overlap (Jaccard): Anyfin Paladin 0.03, Aggro Shaman 0.10. Before step 3 Anyfin Paladin was also the lowest (Jade Druid 0.03, Reno Warlock 0.05).

**Family: combo.** The website lists its type as "Combo". So Miracle Pirate Rogue, the only combo deck, is left out of training in the main test. It has the same class as Midrange Buff Paladin, which stays in training; they share 4 card names.

All five agents use the same first-hand rule, which looks only at card cost, so no rule is missing for this class.

## Games

- 5 styles x 5 opponent agents x 9 opponent decks x 20 games = **4,500 games**, 900 for each style. The same as for each old deck.
- Search depth 10, width 14, random start player, shuffled decks: as before.
- The new deck is always player 1. The opponents are the nine old decks.
- A game that stops with an engine error is played again with a new seed, up to 5 times. In the first data set such games were also played again. Errors are logged and reported.
- Seeds are fixed by the game's name, so the run can be repeated. This is new: the first games had random seeds.
- All raw logs are kept.

## Tests

All use the final method and settings as they are in the paper. Training uses only the stored games of the old decks. 10 random seeds. Every result is reported, good or bad.

| | Test | Main number |
|---|---|---|
| T1 | Main result: all features against raw features, both scaled by deck, LDA, trained on the 8 decks outside the combo family | Accuracy at N=10. Also N=1, 5, 25, 50 |
| T2 | Uneven styles: no fix, the strong fix, the careful fix, no scaling; settings chosen on the training families only | Accuracy at N=10 for an even mix, one style at 40, 60, 80%, and 4, 3, 2, 1 styles |
| T3 | No labels: noise scaling and gap statistic, 1 to 5 styles present | Share of runs with the right number of styles, and ARI, at N=10, 25, 50 with all games, and with 18 players per style |

**What counts as success for T1, the main test:** all features beat raw features at N=10, and the accuracy is not below the lowest of the nine old decks in the same test. T2 and T3 have no pass mark. They are compared with the range of the nine old decks.

Also reported: T1 trained on all nine old decks.

One deck is one case. It can show that the method fails, but it cannot show that it works on every deck.

## Changes after this plan was written

All of these were made on 2026-12-22 (UTC), before the engine check was scored and before any game with the new deck was played.

1. **Engine: the exact last version of the original SabberStone**, commit 1db6e2711a13b9061a5de2cd6fc4a00827203d6b (January 15, 2021), not the ADockhorn copy named above. The original page is offline, so the source was put together from public copies and checked against the git hashes of that commit. A download in early June 2026 was most likely this commit, because nothing changed after January 2021. For the engine files, the two versions differ only in one access keyword.
2. **One change to the engine: Bear Trap.** In every public version, this card of the old deck Midrange Secret Hunter stops the game with "not implemented" (40% of 40 test games with that deck). The stored Hunter games have almost no such errors, so the lab copy must have handled the card in some way that is not recorded. Two versions were tried on 1,800 Hunter games each, with seeds that the engine check does not use: the card works as its text says, or the card does nothing. Both are close to the stored games. The working card is closer (average squared z of the feature differences 1.1 against 2.2, where 1 is chance; win rate 0.387 and 0.363, stored 0.386). So **the working card is used**. The change is in `bear_trap.patch`. This choice used only an old deck. The features of these games and the script are in `bear-trap-comparison/` (added on 2026-12-23).
3. **Seeds do not fix a game completely.** With the same seed, about half of 25 games came out the same on a second run, because part of the engine's randomness does not use the seed. So the run can be repeated only on average. The raw logs are kept.
4. **The test code was checked first** with Miracle Pirate Rogue in place of the new deck. It gave the stored scores again: 24,480 of 24,480.
