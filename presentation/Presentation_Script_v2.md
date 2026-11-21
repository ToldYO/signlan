# Presentation Script (v2): Recognizing Sign Language from Hand Movements

**Matches:** `ASL_Progress_Presentation.pptx`, 12-slide version (updated 27 Oct 2026).

**Total time:** about 10 minutes at a calm pace. If you are short on time, cut slide 7 down to one sentence per model.

**What changed from the old deck:** the accuracy-results slide and the reliability slide were removed, and the problem slide now has two points instead of three. Accuracy numbers and the lost-frames finding now appear only as spoken lines (slides 7 and 10) and in the Q&A, so make sure you know them (see "Backup figures" at the end).

---

## Your preparation plan

### Step 1: Learn the story
The whole talk is one chain. If you can say this from memory, you can't get lost:
> *People can't read sign language, and signs are movements → instead of video I use 21 hand dots → one sign becomes a small table of numbers → I built the pipeline and six models, each for a reason → it all runs in real time on a CPU and works live → my limits are generated data and missing frames → next I switch to real data and test properly.*

### Step 2: One opening line per slide
Say this line first on every slide, then explain. Cover the right column and test yourself.

| # | Slide | Your opening line |
|---|---|---|
| 1 | Title | "My project recognizes ASL words from a normal webcam: fast and private." |
| 2 | The problem | "People can't read sign language, and signs are movements, not poses." |
| 3 | My approach | "Instead of video, I use 21 points per hand." |
| 4 | Core idea | "One sign becomes a small table of numbers: that's all the AI sees." |
| 5 | Pipeline | "Webcam, find the hand, clean up, fix the length, AI model." |
| 6 | Data | "Thirty everyday words; real data identified, practice data used so far." |
| 7 | The models | "Six models, each with a different job, compared fairly." |
| 8 | Speed | "Everything fits easily in real time, with no GPU." |
| 9 | Demo | "It works live, and it's exported for deployment." |
| 10 | Status | "What's done, and what's limiting me." |
| 11 | Next steps | "Each step fixes a limitation I measured." |
| 12 | Summary | "Problem, idea, progress, next." |

### Step 3: Know the six models cold
For each model, know **what it does**, **why you tried it**, and **how it did** (the "how it did" column is no longer on a slide, so you say it, or keep it for questions).

| Model | What it does (say it simply) | Why I tried it | How it did |
|---|---|---|---|
| Random Forest & SVM | Classic ML on features I designed: finger speed, path length | A baseline every deep model must beat | Forest: good. SVM: weakest overall |
| BiGRU + Attention | Reads the sign frame by frame like a sentence; attention picks out key moments | A sign is a sequence | Good first guess, **best shortlist** |
| 1D-TCN | Slides filters along the movement to spot patterns, all at once | Speed with good accuracy, for live use | **Best first guess**, strong shortlist, very fast |
| ST-GCN | Treats the hand as a skeleton graph of connected joints | How fingers move relative to each other carries meaning | Weak so far: needs more data |
| Transformer | Compares every frame with every other frame | Link the start of a sign to its end | Weak so far: needs more data |
| Adaptive ST-GCN | Learns its own joint links and also sees joint speed | Fix the fixed-skeleton limit of the ST-GCN | Weak first guess, better shortlist than ST-GCN |

### Step 4: Practice out loud
1. **Run 1, reading:** read the script aloud with the slides open. Time yourself.
2. **Run 2, notes only:** use just the opening-line table and the models table.
3. **Run 3, slides only:** Presenter View, no script. Reread any slide where you got stuck.
4. **Run 4, with a listener:** a friend or a phone recording, then practise the Q&A at random.

### Step 5: The day before
- [ ] Open the deck on the presenting laptop. **The speaker notes inside the PowerPoint are from the old version**, so print this script or keep it open on your phone instead of relying on Presenter View notes.
- [ ] If you'll show the demo: run `python scripts/demo_webcam.py --model_type tcn` and check the webcam and lighting. Have a backup screenshot or screen recording.
- [ ] Copy the deck to a USB stick and email it to yourself.
- [ ] One final full run, timed.

### Delivery tips
- **Face the audience**, not the screen. Glance at the slide, then talk to people.
- **Pause after each key point.** Pauses sound confident.
- **Say the generated-data limitation calmly, not apologetically.** It shows scientific honesty.
- Speak a bit slower than feels natural.
- If you lose your place, look at the slide title and say its opening line.

---

# The script

## Slide 1: Title  _(~0:40)_

Good morning everyone. My name is Ahmad, and my project is about recognizing American Sign Language words from a normal webcam.

The key idea is in the subtitle: I want it to be fast, so it works in real time, and private, so we never need to store or send someone's video.

This is a progress update covering my first five weeks. I'll go through the problem, my approach, what I've built and measured, and my plan for the rest of the project.

---

## Slide 2: The problem  _(~0:50)_

Let's start with the problem.

**[Point to the first card]** First, there's a communication gap. Millions of Deaf and hard-of-hearing people use American Sign Language, but very few hearing people can read it, and interpreters aren't always available.

**[Point to the second card]** Second, signs are movements, not poses. A word like "hello" or "thank you" isn't a single hand shape; it's a motion that lasts about a second. So the computer has to understand how the hand moves over time, not just look at one picture.

And as the subtitle says, today's tools are hard to use day to day. So my question is: can we recognize signs in real time, on an ordinary computer, without ever keeping the video?

---

## Slide 3: My approach  _(~1:00)_

Here's my approach.

**[Point to the table]** I work with hand keypoints. For every frame, I only keep 21 dots on each hand: their x, y, and z positions. So one frame becomes just 63 numbers, or 126 when both hands are in view.

**[Point to the code]** This is a piece of my code. Each pair of numbers connects two of those dots: four links for the thumb, four for each finger, and a few across the base of the palm. That's how my demo draws the hand skeleton on screen, and it shows that the hand really is just a small set of connected points.

Working with so few numbers gives me three advantages. Speed: it runs in real time on a normal laptop CPU. Privacy: the video is never stored or sent, only the dots. And size: my models are small, between about 69 thousand and 680 thousand parameters.

So my goal is to be fast, light, and private, while still being accurate enough to be useful.

---

## Slide 4: The core idea  _(~0:45)_

Here's the core idea in one picture.

I use a tool from Google called MediaPipe. For every webcam frame, it finds 21 points on the hand: the wrist, and four joints along each finger.

Each point has an x, y, and z position, so one frame becomes 63 numbers.

A sign takes about one second, so I take 30 frames.

That means one whole sign becomes a small table: 30 rows by 63 numbers. That table is the only thing my AI ever learns from. No faces, no background, no pixels.

---

## Slide 5: How the system works  _(~0:50)_

Here's the full pipeline, step by step.

One: a normal laptop webcam, 30 frames per second.

Two: MediaPipe finds the 21 points on the hand.

Three: I clean up the points. I center everything on the wrist and scale by the size of the hand, so it doesn't matter if you're close to the camera or far away, or if your hand is big or small. If the tracker loses the hand for a frame, I fill the gap.

Four: people sign at different speeds, so I stretch or squeeze every sign to 30 frames, about one second.

Five: the AI model reads the movement and picks the word.

**[Point to the bottom bar]** At the bottom is what the user sees: the predicted word and how confident the model is, with the top three guesses, live on screen. The 87 percent here is just an example of the display. And all of this happens in a few milliseconds.

---

## Slide 6: The data  _(~1:00)_

Next, the data.

I picked 30 everyday words in four groups: greetings like hello, thank you, and sorry; actions like eat, drink, and help; things like water, family, and school; and feelings like happy and sad. These are words someone would actually need in a simple conversation, and some look very similar, like eat and drink, which keeps the task honest.

**[Point to 547]** In WLASL, the largest public dataset of individual ASL words, I identified 547 real video clips for these 30 words, already split into training, validation, and test.

**[Point to 150]** Now, I want to be clear about one thing. To build and debug the whole pipeline quickly, I first generated my own practice dataset: 150 animated hand clips, five per word. All the results I'll talk about today come from that generated set. It let me test every part of the system end to end, but it is not yet real signers. Switching to the real WLASL clips is my main next step, and the pipeline is already built to accept them.

---

## Slide 7: The AI part: six models  _(~1:45)_

This is the AI core of the project. Over five weeks I built six models. Each one turns about a second of hand movement into a word, but each does it differently, and I tried each one for a specific reason.

**[Random Forest & SVM, week 2]** Random Forest and SVM are classic machine learning, using features I designed by hand, like how fast the fingers move and how far they travel. Their purpose is to be the baseline: a simple reference that every deep model has to beat.

**[BiGRU, week 3]** The BiGRU with attention reads the sign frame by frame, like reading a sentence word by word. The attention lets it focus on key moments, like the instant the hand changes shape.

**[1D-TCN, week 3]** The 1D-TCN slides small filters along the movement to spot patterns, like a flick or a circle. It looks at the whole sign at once, so it's accurate and very fast, which is ideal for live use.

**[ST-GCN, week 4]** The ST-GCN treats the hand as a skeleton of connected joints, because how the fingers move relative to each other carries meaning.

**[Transformer, week 4]** The Transformer compares every frame with every other frame, so it can link the start of a sign to its end.

**[Adaptive ST-GCN, week 5]** And the Adaptive ST-GCN is my week five improvement. Instead of only using the fixed bone connections, it learns its own links, for example between two fingertips, and it also sees how fast each joint moves.

**[Point to the bottom line]** All of them were trained the same way, with the same data split, and tested on the same clips, so the comparison is fair.

So far, on my practice data, the 1D-TCN was best at getting the word right on the first guess, and the BiGRU was best at having the right word in its shortlist of top picks. The graph models and the Transformer did worse, which makes sense: they have the most to learn, and right now they only have three training clips per word.

---

## Slide 8: Is it fast enough for real time?  _(~0:45)_

The other big question: is it fast enough for real time?

A webcam gives a new frame every 33 milliseconds, so everything has to fit in that window.

**[43.7 FPS]** First, hand tracking runs at almost 44 frames per second on a normal laptop CPU, faster than the 30 frames per second the webcam delivers.

**[5.5 ms]** Second, the 1D-TCN takes about five and a half milliseconds to read a whole sign and pick the word.

**[1.3 ms]** Third, the graph models are the fastest, around one millisecond, and tiny: only 69 thousand parameters.

So the whole system runs comfortably in real time with no graphics card. That's exactly the advantage I was aiming for compared to video-based approaches.

---

## Slide 9: It works live  _(~0:45)_

It's not just numbers on paper: I built a live webcam demo.

**[Point to the sketch]** It shows the hand skeleton, the predicted word, and the model's confidence, all in real time.

I can press one key, M, to switch between the models live, which is a nice way to see how they differ.

And to make it deployable, I exported the models to ONNX, a standard format that runs outside Python, for example in a phone or web app, with optional 8-bit compression to make them even smaller.

[OPTIONAL: if showing the live demo, say "Let me quickly show you," then run `python scripts/demo_webcam.py --model_type tcn`]

---

## Slide 10: Where I am after two months  _(~1:00)_

So where am I after two months?

**[Left column, Done]** I selected and processed the dataset: 30 words and 547 clips. I built the full pipeline, from webcam to keypoints to word. I trained and fairly compared six models. It runs in real time on a CPU and it's private by design. And I added reliability tests and the live demo.

**[Right column, Limitations]** Now what I've learned is limiting me.

The biggest one: my results so far are on generated clips, not real signers.

The data is tiny: only three training clips per word.

The test set is only 30 clips, so a single clip changes the accuracy by about three points. That makes the comparisons less certain than I'd like.

The bigger models, the graph network and the Transformer, need more data to show what they can do.

And from my reliability tests: I tested how the model copes when the hand points shake, and when the tracker loses frames. Shaking barely mattered, but missing frames roughly halved the correct answers. So missing frames are the main weakness.

Each of these limitations directly shapes my next steps.

---

## Slide 11: Next steps  _(~1:00)_

Here's my plan for the rest of the project. I kept it realistic: each step fixes a limitation I measured. No new big ideas, just making it solid.

**[Weeks 6–7]** Real data. I'll download the 547 real WLASL clips, extract the keypoints with my existing pipeline, and retrain all the models. I'll also train with missing frames on purpose, to fix that weakness.

**[Weeks 8–9]** Stronger evaluation. I'll repeat every experiment with several random seeds and report the average and the spread, so the results are trustworthy. And I'll re-tune the graph model now that it has more data.

**[Weeks 10–11]** Deploy and test. I'll compare the full and compressed ONNX models for speed and accuracy, and run a small live test with real signers.

**[Final]** Then the final model choice, the written report, and the live demonstration.

All the tools for this already exist in my code, so this is about plugging in real data and validating, not starting over.

---

## Slide 12: Summary  _(~0:30)_

To sum up.

The problem: sign recognition is usually heavy and not private.

My idea: use only 21 hand points, not video.

My progress: the full pipeline and six models, running in real time on a CPU, tested so far on generated clips.

And next: real WLASL data, solid evaluation, and a test with real users.

Thank you. I'm happy to take any questions.

---

## Likely questions and short answers

### About the models
**Q: Which model would you pick for the app?**
A: Right now the 1D-TCN: it has the best first guess and it's very fast. The BiGRU is a close second if the app shows a shortlist. I'll make the final choice after retraining on real data.

**Q: How accurate is it?** (likely now that there's no results slide)
A: On the generated practice set, the 1D-TCN got the word right first time about 60% of the time, and had it in its top five about 90% of the time. Random guessing would be about 3%. But the test set is only 30 clips, so I treat these as rough until I retrain on real data.

**Q: Why did the graph models and Transformer do worse?**
A: They have the most to learn, and I only had three training clips per word. They're built to find relationships between joints and across time, and that needs more examples.

**Q: Why did the SVM do badly when the Random Forest did well?**
A: Same features, but the Random Forest copes well with little data, while the SVM is more sensitive to scaling and tuning. It's a baseline, so I didn't tune it heavily.

**Q: What's the difference between the ST-GCN and the Adaptive ST-GCN?**
A: The ST-GCN only uses the fixed bone connections. The adaptive version learns extra links, for example between two fingertips, and also gets each joint's speed, not just its position.

**Q: What do "first guess" and "shortlist" mean?**
A: First guess: the top answer was right. Shortlist: the right word was among its top few picks, useful if an app shows suggestions.

### About reliability
**Q: What were the reliability tests?**
A: I took the Adaptive graph model and added two kinds of noise: shaking points (jitter) and lost frames. Small jitter made no difference and large jitter a small drop, but lost frames cut correct answers roughly in half. I also checked calibration, whether the model's confidence matches how often it's right, and it matched closely.

**Q: Why do lost frames hurt so much?**
A: A sign is only about a second long, so losing frames removes a big part of the movement, sometimes the exact moment that tells two signs apart. I'll fix it by training with missing frames on purpose and improving gap-filling.

**Q: Did you test the other models for lost frames?**
A: Not yet. The test is set up so every model can be run through it, and I'll do that with the real data.

### About the project
**Q: Why are your results on generated data?**
A: I built and debugged the whole pipeline first on clips I generated, so every part could be tested end to end quickly. The real WLASL clips are identified and the pipeline accepts them directly. That switch is my next step.

**Q: Why not use a video model? They're more accurate.**
A: Video models need a GPU and process the person's face and surroundings. My goal is real-time recognition on a normal laptop that never stores the video. It's a deliberate trade-off.

**Q: What about facial expressions? They matter in ASL.**
A: True, that's a limitation. I focus on hands only for now. MediaPipe can also track face and body points, so it's a possible extension.

**Q: Left-handed signers, or people closer or further from the camera?**
A: I center on the wrist and scale by hand size, so distance and hand size don't matter, and I augment with random rotation, scaling, and jitter. Left-handed signing isn't handled yet; mirroring the points is a simple augmentation I can add.

**Q: Can it recognize full sentences?**
A: Not yet. It recognizes one word at a time from about a one-second window. Continuous signing is a much harder problem.

**Q: If you don't know an answer:**
"That's a great question. I haven't tested that yet, but I'd approach it by ..." (then give one sensible idea).

---

## Backup figures: only if someone asks

The slides deliberately avoid accuracy percentages. If asked, answer honestly and add: *"on the generated practice set, with a small test set, so I treat them as rough."*

| What | Figure |
|---|---|
| 1D-TCN | First guess 60%, shortlist (top 5) 90% |
| BiGRU | First guess 50%, shortlist 93% |
| Random Forest | First guess 57%, shortlist 77% |
| SVM | First guess 40%, shortlist 37% |
| ST-GCN | First guess 20%, shortlist 70% |
| Transformer | First guess 13%, shortlist 60% |
| Adaptive ST-GCN | First guess 20%, shortlist 80% |
| Random guessing (30 words) | about 3% |
| Lost frames (Adaptive ST-GCN) | first guess drops from 20% to 10% |
| Calibration error | about 6% |
| Hand tracking speed | 43.7 FPS on a CPU (webcam budget: 33 ms per frame) |
| Decision time | 1D-TCN 5.5 ms per sign; graph models ~1.3 ms |
| Model size | 69K (ST-GCN) to 680K parameters |
| Data | 547 real WLASL clips (383 / 94 / 70); 150 generated clips used so far (90 / 30 / 30) |
