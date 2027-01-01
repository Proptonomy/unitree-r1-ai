# What we learned about walking to another room without help

One day and a party with our R1 AIR, 2026-12-31 and the night after. The code is in [`tools/autonomy`](../tools/autonomy/README.md), what others do is in [autonomy-research.md](autonomy-research.md).

**In short.** The robot walked three times between two rooms with nobody steering, one step at a time, and touched something with its sides four times. A version that walks without stopping arrives in
69 of 70 trips there and back in a simulator and had not walked on the real robot when this was written. The two biggest surprises were pictures that came late without anyone noticing, and a floor check that could be completely wrong.

## What worked

| What | Evidence |
|---|---|
| A map from above and one plan for the whole way, instead of rules for each step | same made-up kitchen, 64 cm doorway: rules only 0 of 200 trips, with the map 599 of 600 |
| The model says where the way is, the floor check says how far | the model points 50 to 240 pixels wrong, which is a few degrees of direction but up to a metre of distance at 3 m |
| Two looks from different places cross where the goal is | needs no depth; used as soon as the directions differ by more than 12 degrees |
| The newest look is trusted before the map | a long way round can come from an old, smeared part of the map, so it looks again before it takes one |
| Asking the model about glass, and counting no answer as glass | 20 pictures, each asked twice: 20 of 20 questions with glass answered right, no false alarm in the others, 0.74 s in the middle. Small, and from one home |
| A door sill with a run-up of 1 m and big steps | over it, leaned 9 degrees. From a standstill it caught on the sill |
| Steering all the time while walking | 0 to 3 degrees off course in 14 of 16 walks |
| Following its own trail back (simulator) | 20 s, against 32 s for finding the way (22 to 30 s against about 50 s before the last two bugs were fixed) |
| Fixed reflexes for short moves, a slower mind for the rest | an answer in 0.58 s in the middle |

## What went wrong, why, and what we changed

| What happened | Cause | Fix |
|---|---|---|
| Walked into a table top | The floor goes on under a table, so measuring where things meet the floor puts it too far away | Work out the real height and distance of everything up to 1.30 m; table tops count as nearer than the floor behind them |
| "3 m free" with a sofa back 1 m ahead | `free.py` takes the largest flat plane near the feet for the floor, and the sofa back was the largest | `ground.py`: a model first says which pixels are floor, and the plane is fitted only to those. Little floor right in front of the feet means 0.3 m free |
| Turned on the spot beside an obstacle for two minutes | Every look chose a side again | Pick a side and stay on it (165 of 200 trips in an earlier, easier practice kitchen), take the side with more floor (174 of 200), and then the map (599 of 600 in the present one) |
| Touched a glass cabinet, or the post beside it, with 25 cm to spare | The rule about glass only looked straight ahead | 45 cm to the side as well. Floor beside glass that was not seen counts as glass |
| Touched a table or bench, a door frame and a post | Not proven. The sums point at late pictures and a fixed tilt, which together need about 40 cm of room at the side | Stamped pictures, the real tilt, and a plan of its own for doorways (in the simulator, touches at the posts went from 5 in 120 trips to 1 in 75). Not tried on the robot yet |
| Kept pushing after a touch, for up to two seconds | Nothing felt it. The pose log did show it: at all four touches the body swung round at 49 to 88 degrees a second without having been asked to turn | `flow` stops when the body swings faster than 48 degrees a second by itself, and says which side. The unseen thing goes on the map there, then a step back and round it. Tried with a made-up robot only, and a hard step could look the same |
| Things on the map were turned or shifted | Pictures are about 0.3 s old, but one in ten turns was seen 1.4 s late or more. They were dated on arrival, so a late one looked fresh | The robot stamps each picture. Older than 0.5 s: stand still |
| The simulator said all was well | It used one fixed delay, so the worst problem could not show | Late bursts of 1.4 s in the simulator |
| One look at a distance is often 10 to 20 % off | We first blamed the lean, because the code always assumed 5 degrees and the robot leans 1 to 9. The real tilt gave no clear gain on 5 walks, and the lens, camera tilt and leg distance turned out right (see "Calibration"). What is left is scatter: about 12 % for one look at one floor edge | `ground.py` gets the real tilt anyway, and the map puts several looks together |
| About 1.5 % of the pictures are broken: black or in wrong colours from some row down | Cause unknown. The first check looked for green areas and found none of 19 | The break always comes after a multiple of 16 rows, so look for a jump there (`eyes/picture.py`) |
| Stepped back for no reason after every long turn (simulator) | The clock for "I stand still for no reason" kept running during turns | Start it again after each turn |
| Stood in front of open floor until it gave up (simulator) | The plan could name a next spot 12 cm away, which the legs count as already there | The next spot is at least 28 cm away when the way is longer than 30 cm |
| "Too tight" to lie down on an open floor | A map put together while turning smears | One fresh look decides whether the floor is free, a second look confirms it |
| Said "I'm standing" while lying on the floor, and did not know its battery | The model behind the voice was never told | One line with posture, current move and battery in every question |
| Answered from what it saw a minute ago | An older line in the talk won over the new picture | The picture and the state of the body go last, right beside what was just said |
| Said "I can't see the picture" to questions that had nothing to do with seeing, 54 of 246 answers in one exam run | The prepaid credit for the model that sees had run out during the exams. A backup model that only reads took over without a word, and it had been told to say it can't see. The glass check asks the same model and gets no answer, which counts as glass, so walking alone is blocked too | The program notices the refusal, and the backup mentions seeing only when somebody asks about it. A small model on the laptop (Qwen3-VL 4B, 4 bit) now describes the picture in words for the backup: 92 % of 164 answers, 0.51 s in the middle. It must not guard the glass, see the next row |
| A small model on the laptop as the glass check (tried on the 20 pictures, not used) | It names the wrong side or nothing: it missed 5 of the 10 that matter when asked for directions, and 7 when asked for boxes, in 1.6 to 2.3 s. The floor model's own window and mirror classes missed the glass door in 3 pictures | Without the real check the robot does not walk alone. Going, following and exploring refuse at once and say why |
| A move ran for a sentence that was not finished | Fast answers are prepared while people still talk, and are often thrown away | A move runs only when its sentence is confirmed, and once |
| A planned step was wrong because a reflex had turned the robot in between | Two minds with one body | One program sends all moves and refuses a plan older than the last reflex |
| Places 3 m away were put on the map at about 2.1 m | The floor check got the real tilt, but the sums for the *goal* assumed 3 degrees forward. The robot had stopped leaning 3.8 degrees back. Another time that day it stood 8.6 degrees forward | The tilt goes into every distance, measured at the moment of the picture. No fixed number is right: we have seen 4 degrees back to 9 forward, and it changes with every stop |
| Walked round an armchair for half a minute to reach a globe behind it | The goal could not be reached, and nothing said that close is close enough | Within 1.5 m, with the only way leading off to the side or a long way round, three looks in a row: it has arrived |
| `back 0.2` goes 0.4 to 0.7 m | Backwards the robot walks on for about half a metre after the stick is let go | `nudge`: a short push of the stick with an optional counter-push, also sideways, measured by the legs. Tried with a made-up robot only |
| The pictures came late again | The laptop was indexing files, with 20 processes waiting for the processor. A video conversion made it worse | Look at the load before a walk; do heavy work on another machine |
| A second gesture was refused | The arms are busy (mode 831) until the first one is over | Gestures wait in line, at most 9 s |
| The walking code did not parse for about seven minutes, and all tests were green | A `//` comment put into a long line swallowed the end of it. No test loaded that file | A test that walks three practice trips, and one that loads every script. Lines this long make the mistake easy, so comments inside them have to be `/* */` |
| Said the music was playing while the room heard nothing, for about ten minutes | The laptop was muted, and a muted laptop sends silence at full speed. We had counted bytes | Measure how loud the data is ([`loud.py`](../tools/onrobot_audio/README.md)) |
| The voice did not come back after the robot had been switched off and on, until we started it by hand a quarter of an hour later | The program gave up after four tries while the robot was off. Later it died with the terminal window it ran in | It waits for the robot as long as it takes, and runs without a window |
| Called by name three times, no answer | The small model took "Hey, Prophy." for people talking to each other | `calls()` in `heard.mjs`: the name and little else always gets an answer |
| Answered its own voice | The ears wrote "apologize" for "apologise", so the line did not count as its own | One letter may differ in words of five letters or more. **Not solved:** outside, with weak Wi-Fi, a sentence came back 22 s later and was answered |
| Its speech broke up in a full house | Gaps of up to 0.65 s in the Wi-Fi | `pace.mjs`: speech goes half a second ahead, silence never does, so answers start as fast as before |
| The note about its own state said "lying on the floor" while it stood, twice | People had switched it off, moved it and stood it up. The note was what we wrote last | Read posture and mode from the body at every start, before the first word. Still done by hand |
| Argued five times that it lay on the floor while it lay on a sofa, and a person standing next to it said so | The body only measures its tilt. `posture.mjs` turned every flat body into "on the floor" | It now says "lying down or leaning far back", that it can't feel what it lies on, and that whoever tells it where it is, is right |
| Asked to lock its legs, it said "Locking in" and "I'm locked in". The legs were loose | The small model has no such move, passed the wish on as a question, and talked as if it had been done | Corrected aloud within half a minute and written into its status note. **Not solved in code:** a claim about the body should be checked against the mode before it is spoken |
| Found good floor to lie on, then wandered off and looked elsewhere for a minute | With its back to that floor a table was 25 cm in front of it, and `bed` simply went on searching | It steps 0.3 to 0.6 m further onto the floor it has just checked, looks again and turns around. In the simulated room 25 moves became at most 4 turns and a step. Done once by hand on the robot; the new code has not run on it yet |
| No pictures for two minutes, outside on wet stone | The head camera dropped off USB for a moment and came back as `/dev/video1`; Unitree's program only opens `/dev/video0`. Why it dropped off is unknown: water, or a plug loosened by a fall | `eyes/camera_again.sh`, about 10 s |
| On the ground outside at least twice, and we can't say whether it fell or was laid down | Somebody steered it with the remote, and nothing on the robot kept the seconds before | Not done: keep the last ten seconds of tilt, mode and remote keys on the robot |
| Apologised aloud every half hour that its voice had dropped out, also at two in the morning | The speech service ends each session after 30 minutes | A planned restart comes back with a small sound, a real failure still says sorry. Tested on made-up logs only |

## Limits we measured

| What | Measured |
|---|---|
| Battery | 37 % to 20 % in 29 minutes of walking, standing and talking, about 0.6 % a minute, also when it only stands |
| Battery, other states | standing still 0.5 % a minute, sitting limp 0.45 % (59 % to 20 % in 86 minutes), walking and dancing outside about 1 %. Switching off camera, voice and music changed nothing we could measure: 1.7 A before and after. So rest means the button on the battery |
| Pictures in the dark | at quality 68 instead of 88 the traffic fell from 552 to 328 kB/s and the average ping from 254 to 140 ms |
| Unitree's twist (mode 604) | 29 s; its motion file stays within 31 cm of where it starts. We leave 1 m free all round |
| Room at the side | passing something 25 cm from the middle of the body touches it with the arm or hand |
| Where 119 s went on the first trip | walking 37 s, turning 28 s, standing still 53 s |
| Narrowest openings it went through | a doorway of about 60 cm, a gap of about 63 cm between two pieces of furniture |
| Nothing to see right in front of the feet | nearer than about 0.5 m; the first floor `ground.py` judges is 0.6 to 0.7 m ahead |
| Thick, soft blanket | forwards fine, leaned 7 degrees. Backwards it leaned 14 and stopped itself |
| Lying down with Unitree's own FSM 702 | 4.7 s, hardest bump 4.2 to 4.3 g, most likely when the trunk falls back at the end |
| Getting up with FSM 701 | upright 1.0 s after the command |
| Exploring a room alone | 4.4 m in 80 s with one bump (the table top), then 5.1 m in 64 s without |

### Calibration

From a film of the robot's own walking and its pose log ([`calibrate_turns.py`, `calibrate_eyes.py`](../tools/autonomy/README.md#exams)). The film is not in the repo.

| What | Measured |
|---|---|
| Lens (equidistant, 502 pixels per radian) | right within 1 to 3 %, depending on how the turns are averaged: 26 pairs of pictures from about 14 turns, with the robot at rest before and after. The picture turned as far as the legs felt |
| Camera tilt | about 17.6 degrees; the code assumes 17.16. Single turns scatter by about 2.5 degrees |
| Picture delay, taken to arrived | 0.26 to 0.28 s, without the late bursts |
| Distance felt by the legs | fits the floor edges best when multiplied by 1.00 to 1.05, so no constant error found |
| One look at one floor edge | scatters by 12 % of its distance, about 20 cm at 1.6 m |

Two attempts failed. Fitting delay, tilt, legs and lens all at once gave different answers on the two halves of the film (3.0 and 4.5 degrees of extra tilt, and 7.5 on all of it), so we believe none of them.
And as long as the error was counted in metres, the best fit simply shrank the world, because in a smaller world every error is smaller. It has to be divided by the distance.

Not measured: the highest step, stairs, slopes, how far one battery reaches, carrying something while finding the way. No distance has been held against a tape; "metres" are what the legs felt.

## Exams

The same questions are asked after a change, and only what measures better stays.

| Exam | Result |
|---|---|
| Conversation, 78 answers, before it had pictures | 95 %, 0.26 s in the middle |
| Conversation, 106 answers, first with pictures | 91 %, 0.30 s |
| Conversation, 126 answers, with walking and following | 97 %, 0.43 s |
| Conversation, 246 answers, with several people talking to each other | 92 %, those cases 95 %, 0.58 s |
| Glass, 40 answers about 20 pictures | none missed, no false alarm, 0.74 s |
| Distance, old check | 0.25 m wrong in the middle, 1.09 m in the worst tenth, 9 of 41 walks more than half a metre |
| Distance, new check | 0.26 m, 0.57 m, 4 of 23 |

- The new questions came in with the new abilities, so the percentages of two rows can't be compared directly.
- The new distance check is better in the worst cases and not in the middle. It was judged on fewer walks, because the exam only counts a walk when the check answers and sees something within 2.9 m.
- The public [`mind_exam.mjs`](../tools/autonomy/evals/mind_exam.mjs) has the same kinds of questions without our prompt and pictures, so it will not give these numbers.

## The ladder

The far goal is a trip to a shop and back. A rung counts when it has passed three times in a row.

| Rung | Passes when | State |
|---|---|---|
| 1 See, talk and move as one | conversation exam 95 %, answers within 0.6 s, never claims a move it did not make | 92 %, 0.58 s |
| 2 Walk where it means to | within 10 cm and 5 degrees over 1 m, with a tape | direction mostly, distance 5 cm short to 28 cm too far by the legs |
| 3 Explore a room | 10 minutes without a touch, never near glass | one minute |
| 4 Doors and door sills | through every open door of a home | one sill, one narrow doorway |
| 5 Know the way at home | "go to the kitchen" from any room | three trips between two rooms, with touches |
| 6 Follow someone through two rooms | 10 m | simulator only |
| 7 Carry something | a drink from one room to another | the hands are fists; see [`tools/carry`](../tools/carry/README.md) |
| 8 Outside, with someone beside it | pavement, gravel, snow, slopes, kerbs | about 20 minutes on wet stone at night, steered by a person with the remote, on the ground at least twice. Never by itself |
| 9 Traffic, with someone beside it | ten crossings without a mistake | never tried |
| 10 The shop, together, then alone | in, find one thing, pay, home on one battery | never tried |

## Too careful: rugs, doors and tables (1 January 2027)

Asked to lie down in a room with three metres of empty rug in front of it, the robot turned on the spot 49 times and walked one step in five minutes. In two days of walking it had touched something with its sides four times, lightly, so its caution cost far more than it saved.
Replaying the stored pictures showed five mistakes. None of them was about balance or legs.

| What went wrong | Why | Now |
|---|---|---|
| A white rug was "a thing, 30 cm ahead" | the model that names things said "bed"; the depth model measured it at floor height, but was only ever asked about things that rise | what measures within 4.5 cm of the floor is floor, unless it is glass, a person, a wall, a door or stairs |
| "Glass left, 0 m" on open floor | leaning back, the camera sees the floor only from 0.8 or 0.9 m on, and floor it does not see counted as glass | rows it cannot see yet are skipped; a window whose floor it never sees stays closed |
| An inner door with a pane in it was a window | one question, "glass left, ahead or right?", closed a whole direction | a second question at the same time names the kind. A window, garden door or mirror closes the direction as before. An inner door or a cabinet is a thing that stands where the floor check measures it |
| It headed for the door post | the language model is right about what it sees, but points up to a tenth of the picture too far to the right, always in the same way | measured with a red ball at 96 known places and straightened: at nine real doorways the error fell from 9 % of the picture (13 degrees) to 1.6 % (2 degrees) in the middle |
| It walked round a table instead of up to it | the goal lay on or behind the table, so the way led round it | it heads for the floor in front of the first thing on the line, and stops 30 to 50 cm from the edge. Not for rooms and doorways: there it does go round |

Also new: after four big turns without a step it faces the goal, forgets its map and looks afresh; the search for a place to lie down uses the whole width of each look (five looks for a full turn, not eight); and a crash in one of the three loops stops the other two and the legs.

Measured on stored pictures and in the simulator, **not yet on the robot**:

| What | Before | After |
|---|---|---|
| 48 looks of that evening: a good place to lie down found in | 0 | 13, the first at the second look |
| The same looks: may take a step | 4 | 21 |
| Real windows and garden doors let through, 6 pictures, 30 looks | not run again | 0 |
| Simulator, an open door with a pane in it | 0 of 10 trips | 28 of 30, no touches |
| Simulator, the same door without a pane | 30 of 30, 1 touch | 40 of 40, no touches |
| Simulator, 800 stop-and-go trips | 799, no touches | 800, 1 touch |
| Distance by eye against distance by legs, 39 walks | 0.22 m off in the middle | the same |

A narrower strip for the free distance (28 instead of 33 cm to each side) was tried as well and dropped: twice as many walks were off by more than half a metre.

## Open questions

- Why are pictures late? The robot's stamps now say when a picture was asked for, when it was answered and how long the way took, so the next recorded walk can tell.
- Does walking without stopping hold up on the real robot? The simulator has no balance, no people and no glass, and its body is a little too narrow.
- Is the new floor check right by a tape, at 0.8, 1.5 and 2.5 m?
- Do the microphones tell where a voice comes from in a real room with an echo? `ears.mjs` has only heard made-up voices.
- How much room do people want? Studies say about 0.9 m between middles when passing; we have not asked anyone.
- Does the swing of the body really tell a touch from a hard step? The limit of 48 degrees a second comes from only four touches, and it knows nothing about a touch from the front. Nobody has looked at the motors for it yet.

## Ideas

Tried since, at least in the simulator: walking in curves, thinking about the next step during this one, waiting for a sharp picture instead of a fixed time, reading a doorway exactly, stepping back out of a corner,
noticing that it stands still for no reason, feeling a touch at the side.

Not tried:

- Keep the map, with its rooms, doors and glass, from one day to the next. The trail is only good for three minutes after a restart, because the legs count from zero again.
- Recognise places from pictures, so it knows where it is after being carried or switched off ([research, 11](autonomy-research.md)).
- Choose among curves with the real stopping distance and a margin that grows with the age of the picture ([research, 2.2](autonomy-research.md)).
- Measure things at its sides from how they move in the picture while it walks ([research, 1.5](autonomy-research.md)).
- Faster half turns, and fewer small turns in a row.
- Hold the arms close to the body in narrow places. They are Unitree's while it walks.
- Measure the legs on the way back: the same door, seen twice.
- Ask someone the way after a minute without progress.
- Turn back in time for the battery to last.
- Say one short thing on the way, never the same twice, and look at people it passes.
- Replay the film of every trip against the plan and let it find its own mistakes while it charges.
- A softer lie-down: stretch the last fall back from 0.5 to 1.0 s ([research, 10.2](autonomy-research.md)).
