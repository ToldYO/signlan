# Presentation Script: Recognizing Sign Language from Hand Movements

**Total time:** about 13–14 minutes at a calm pace. If you have only 10 minutes, shorten slide 7 (one sentence per model) and slide 10 (just "jitter is fine, lost frames hurt").

The same script is in the PowerPoint speaker notes. In Presenter View you can read it from your laptop while the audience sees only the slides.

---

## Your preparation plan

### Step 1: Learn the story (day 1, 15 min)
The whole talk is one chain. If you can say this from memory, you can't get lost:
> *Sign recognition is heavy and not private → I use 21 hand dots instead of video → I built the pipeline and six models, each with a different purpose → the TCN and BiGRU work best, and everything runs in real time → lost frames are the main weakness → next I switch to real data and test properly.*

### Step 2: Learn one opening line per slide (day 1, 20 min)
Say that line first on every slide, then explain. Cover the right column and test yourself.

| # | Slide | Your opening line |
|---|---|---|
| 1 | Title | "My project recognizes ASL words from a normal webcam: fast and private." |
| 2 | Problem | "Signs are movements, and today's systems need heavy video processing." |
| 3 | My approach | "Instead of video, I use 21 points per hand." |
| 4 | Core idea | "One sign becomes a small table of numbers: that's all the AI sees." |
| 5 | Pipeline | "Webcam, find the hand, clean up, fix the length, AI model." |
| 6 | Data | "Thirty everyday words; real data identified, practice data used so far." |
| 7 | The models | "Six models, each with a different job, from a simple baseline to graph networks." |
| 8 | Results | "The TCN is best at the first guess; the BiGRU is best at the shortlist." |
| 9 | Speed | "Everything fits easily in real time, with no GPU." |
| 10 | Reliability | "Shaking points are fine; lost frames are the main weakness." |
| 11 | Demo | "It works live, and it's exported for deployment." |
| 12 | Status | "What's done, and what's limiting me." |
| 13 | Next steps | "Each step fixes a limitation I measured." |
| 14 | Summary | "Problem, idea, progress, next." |

### Step 3: Learn the six models cold (day 1, 15 min)
This is the part people ask about most. For each model, know **what it does** and **why you tried it**, and **how it did**:

| Model | What it does (say it simply) | Why I tried it | How it did |
|---|---|---|---|
| Random Forest & SVM | Classic ML on features I designed: finger speed, path length | A baseline every deep model must beat | Forest: good on both. SVM: the weakest overall |
| BiGRU + Attention | Reads the sign frame by frame like a sentence; attention picks out key moments | A sign is a sequence | Good first guess, **best shortlist** |
| 1D-TCN | Slides filters along the movement to spot patterns, all at once | Speed with good accuracy, for live use | **Best first guess**, strong shortlist, very fast |
| ST-GCN | Treats the hand as a skeleton graph of connected joints | How fingers move relative to each other carries meaning | Weak first guess, fair shortlist: needs more data |
| Transformer | Compares every frame with every other frame | Link the start of a sign to its end | Weak first guess, fair shortlist: needs more data |
| Adaptive ST-GCN | Learns its own joint links and also sees joint speed | Fix the fixed-skeleton limit of the ST-GCN | Weak first guess, but a better shortlist than ST-GCN |

**Two terms you must explain clearly:**
- **First guess:** was the model's top answer correct?
- **Shortlist:** was the right word among its top few picks? (Useful because an app can show suggestions.)

### Step 4: Practice out loud (days 2–3)
1. **Run 1, reading:** read the script below aloud with the slides open. Time yourself.
2. **Run 2, notes only:** use just the opening-line table and the models table.
3. **Run 3, slides only:** Presenter View, no script. Where you got stuck, reread that slide's section.
4. **Run 4, with a listener:** a friend or a recording on your phone. Then practise the Q&A section: have them ask questions at random.

### Step 5: The day before
- [ ] Open the deck on the laptop you'll present with. Check Presenter View shows the notes.
- [ ] If you'll show the demo: run `python scripts/demo_webcam.py --model_type tcn` and check the webcam and lighting. Have a backup screenshot or short screen recording in case it fails.
- [ ] Copy the deck to a USB stick and email it to yourself.
- [ ] One final full run, timed.

### Step 6: Just before you start
- [ ] Deck open on slide 1, Presenter View on, phone silent.
- [ ] Water nearby. Take one slow breath before your first sentence.

### Delivery tips (demeanor is graded)
- **Stand facing the audience**, not the screen. Glance at the slide, then talk to people.
- **Pause after each key finding** ("The TCN was right straight away more often than any other model." Pause). Pauses sound confident.
- **Say the limitation about generated data proudly, not apologetically.** It shows scientific honesty, and graders reward that.
- **On slides 8 and 10, point at the slide.** "You can see the TCN has the most dots here." "Look how much shorter the bar gets when frames are lost." The visuals do the work for you.
- Speak a bit slower than feels natural. Nervousness speeds you up.
- If you lose your place, look at the slide title and say its opening line.

---

# The script

## Slide 1: Title  _(~0:45)_

Good morning everyone. My name is Ahmad, and my project is about recognizing American Sign Language words from a normal webcam.

The key idea is in the subtitle: I want it to be fast, so it works in real time, and private, so we never need to store or send someone's video.

The drawing on the right is actually what my system "sees": not a video of a person, just 21 dots on the hand. I'll explain why that matters in a moment.

Over the next few minutes I'll cover the problem, how my approach differs from existing work, what I've built and measured so far, and my plan for the rest of the project.

---

## Slide 2: The problem  _(~1:00)_

Let's start with the problem.

First, there's a communication gap. Many Deaf and hard-of-hearing people use American Sign Language, but very few hearing people understand it, and interpreters aren't always available.

Second, signs are movements. A word like "hello" isn't a single hand shape; it's a motion that lasts about a second. So the computer has to understand how the hand moves over time, not just look at one picture.

Third, most existing systems work on full video. That needs a powerful graphics card, and it means recording the person's face, their room, everything. That's a privacy problem, and it makes these tools hard to run on a normal laptop or phone.

So my question is: can we recognize signs in real time, on an ordinary computer, without ever keeping the video?

---

## Slide 3: State of the art vs. my approach  _(~1:15)_

Let me explain my approach.

Instead of working with the whole video, I only use 21 points on each hand: their x, y, and z positions. Look at the right column: that is all my model ever sees. One frame becomes just 63 numbers, or 126 with two hands.

Working with so little data gives me three big advantages. First, speed: it runs in real time on a normal laptop CPU, with no GPU. Second, privacy: the video is never stored or sent, only the dots. Third, size: my models are small, between about 70 thousand and 680 thousand parameters.

So the goal of my approach is not "the highest accuracy in the world". It is being fast, light, and private, while still being accurate enough to be useful.

---

## Slide 4: The core idea  _(~0:45)_

Here's the core idea in one picture.

I use a tool from Google called MediaPipe. For every webcam frame, it finds 21 points on the hand: the wrist, and four joints along each finger. That's what you see on the left: the teal dot is the wrist, the orange dots are the joints.

Each point has an x, y, and z position, so one frame becomes 63 numbers.

A sign takes about one second, so I take 30 frames.

That means one whole sign becomes a small table, 30 rows by 63 columns. That table is the only thing my AI ever sees. No faces, no background, no pixels.

---

## Slide 5: How the system works  _(~1:00)_

Here's the full pipeline, left to right.

One: a normal webcam.

Two: MediaPipe finds the 21 points on the hand.

Three: I clean up the points. I move everything so the wrist is at zero, and I scale by the size of the hand. That way, it doesn't matter if you're close to the camera or far away, or if your hand is big or small. If the tracker loses the hand for a frame, I fill in the gap.

Four: people sign at different speeds, so I stretch or squeeze every sign to the same length.

Five: the AI model reads that movement and picks the word.

At the bottom is what the user sees: the predicted word and how confident the model is, live on screen. The example here is just to illustrate the display.

---

## Slide 6: The data  _(~1:00)_

Next, the data.

I used WLASL, the largest public dataset of individual ASL words, recorded from many different signers.

I picked 30 everyday words across four groups: greetings like hello and thank you; actions like eat, drink, and help; things like water, family, and book; and feelings like happy and sad. I chose words that someone would actually need in a simple conversation, including some that look very similar, like hello and goodbye, or eat and drink, to make the task honest.

In WLASL I identified 547 real video clips for these 30 words, already split into training, validation, and test.

Now, I want to be clear about one thing. To build and debug the whole pipeline quickly, I first generated my own practice dataset: animated hand clips, a handful per word, each word with its own movement pattern. All the results I'll show today come from that generated set. It let me test every part of the system end to end, but it is not yet real signers. Moving to the real WLASL clips is my main next step, and the pipeline is already built to accept them.

---

## Slide 7: Six models, each with a different job  _(~1:45)_

This is the AI core of the project. Over five weeks I built six models. Each one learns to turn about a second of hand movement into a word, but each one does it differently, and I tried each one for a specific reason.

**[Point to top-left card]** Random Forest and SVM are classic machine learning. I gave them features I designed by hand, like how fast the fingers move and how far they travel. Their purpose is to be the baseline: a simple reference point that every deep learning model has to beat to be worth it.

**[Top-right]** The BiGRU with attention reads the sign frame by frame, like reading a sentence word by word. The attention layer lets it focus on the moments that matter most, like the instant the hand changes shape. I tried it because a sign is a sequence, and this is the classic way to read a sequence.

**[Middle-left]** The 1D-TCN slides small filters along the movement to spot patterns, like a quick flick or a circle. It looks at the whole sign at once instead of step by step, so its purpose is speed with good accuracy, which is ideal for live use.

**[Middle-right]** The ST-GCN treats the hand as a skeleton: a graph where joints are connected like real bones. The idea is that how the fingers move relative to each other carries meaning.

**[Bottom-left]** The Transformer compares every frame with every other frame. Its purpose is to connect the start of a sign with its end, even when they are far apart in time.

**[Bottom-right]** And the Adaptive ST-GCN is my week five improvement on the graph model. Instead of only using the fixed bone connections, it learns its own links, for example between two fingertips that aren't physically connected, and it also sees how fast each joint moves, not just where it is.

All of them were trained and tested the same way, so the comparison is fair.

---

## Slide 8: Results: how well did each model do?  _(~1:30)_

So how well did each model do? I tested them on practice clips they never saw during training, and I look at two things.

**[Point to column headers]** First guess: was the model's top answer correct? Shortlist: was the right word among its top few picks? The shortlist matters because a real app can show a few suggestions for the user to choose from.

**[Point to the 1D-TCN row]** The 1D-TCN was the best on first guess. It was right straight away more often than any other model, and it is also very fast, which matters for live use.

**[Point to the BiGRU row]** The BiGRU was the best at the shortlist. Almost every time, the right word was among its top picks. Its attention on the key moments of a sign really helps here.

The Random Forest baseline did surprisingly well on first guess, which shows my hand-made features capture a lot. But the deep models clearly beat it on the shortlist. The SVM was the weakest of the classic models.

**[Point to the bottom three rows]** The graph models and the Transformer were the weakest on first guess. That's a real finding, not a bug: these are the models with the most to learn, and with only a handful of training clips per word they simply don't have enough data yet. The Adaptive graph model already has a better shortlist than the original graph model, so the week five changes are going in the right direction. I expect these models to benefit most when I move to the real WLASL data.

---

## Slide 9: Is it fast enough for real time?  _(~0:45)_

The second big question: is it fast enough for real time?

A webcam gives you a new frame every 33 milliseconds, so everything has to fit in that window.

First, the hand tracking runs at almost 44 frames per second on a normal laptop CPU, which is faster than the camera itself.

Second, the TCN takes about five and a half milliseconds to read a whole sign and decide the word.

Third, the graph models are even faster, around one millisecond, and tiny.

So the whole thing runs comfortably in real time with no graphics card. And the deep models are much faster than the Random Forest baseline. This is exactly the advantage I was aiming for compared to the video-based approaches.

---

## Slide 10: Testing reliability, not just accuracy  _(~1:15)_

In week five I went beyond "how accurate is it" and asked "how reliable is it", because a real webcam is messy.

I took my newest model, the Adaptive graph model, and tested it under two kinds of problems. Jitter, when the hand points shake, and lost frames, when the tracker briefly loses the hand.

**[Point to the bars]** Each row on the left is one condition, and the bar shows how much the model still gets right compared with clean tracking.

Small jitter made no difference at all. Large jitter caused only a small drop. But losing frames hurt the most: the model got far fewer signs right, roughly half as many as with clean tracking.

That's a really useful finding, because it tells me exactly what to fix next: better gap-filling, and training the model with missing frames on purpose.

**[Point to "Confidence check"]** I also added a confidence check, called calibration. Neural networks are often over-confident, so I checked whether the confidence the model reports matches how often it is actually right. It matched closely, so the confidence shown in the demo is fairly trustworthy. That matters for a real user.

The overall accuracy of this model is still low because it needs more data, but this testing setup is now in place for every future model.

---

## Slide 11: It works live  _(~0:45)_

It's not just results on paper: I built a live webcam demo.

It shows the hand skeleton on screen, the predicted word, and how confident the model is, all in real time. On the left is a sketch of that display.

I can press one key to switch between the models live, which is a great way to see the differences between them.

And to make it deployable, I exported the models to ONNX, a standard format that runs outside Python, for example in a phone or web app, with an option to compress them to make them even smaller.

[OPTIONAL: if you are showing the live demo, say: "Let me quickly show you." Then run: `python scripts/demo_webcam.py --model_type tcn`]

---

## Slide 12: Where I am now  _(~0:45)_

So where am I after two months?

On the left, what's done. I identified and processed the dataset. I built the full pipeline from webcam to word. I trained and fairly compared six models. It runs in real time on a CPU and it's private by design. And I added reliability testing and a live demo.

On the right, what I've learned, and what's limiting me. The biggest one: my results so far are on generated clips, not real signers. And the data is tiny: only a few training clips per word. The test set is small, so a single clip moves the results noticeably, and results change a bit between training runs. That's also why the bigger models, like the graph network and the Transformer, underperform right now: they need more examples. And from week five, I know missing frames are the main weakness.

These limitations directly shape my next steps.

---

## Slide 13: Next steps  _(~1:00)_

Here's my plan for the rest of the project. I kept it realistic: every step fixes a limitation I actually measured. No brand-new big ideas.

Weeks 6 and 7: real data. I'll download the real WLASL clips for my 30 words, extract the keypoints with my existing pipeline, and retrain all the models. Some WLASL video links are broken, so I expect to get fewer than the full set. That's fine: it's still several times more data than I have now. I'll also train with missing frames on purpose to fix that weakness.

Weeks 8 and 9: stronger evaluation. I'll repeat each experiment with several random seeds and report the average and the spread, so the results are trustworthy. I'll also re-tune the graph model now that it has more data.

Weeks 10 and 11: deploy and test. I'll compare the full and compressed ONNX models for speed and accuracy, and do a small live test with real signers.

And finally, the final model choice, the written report, and the live demo.

All the tools for this already exist in my code: keypoint extraction, training, evaluation, the demo. So this is about plugging in real data and validating, not starting over.

---

## Slide 14: Summary  _(~0:30)_

To sum up.

The problem: sign language recognition today is usually heavy and not private.

My idea: use only 21 points on the hand instead of the whole video.

My progress: the full pipeline and six models built and compared, running in real time on a normal CPU, validated so far on my generated practice data.

And next: the real WLASL data, more solid evaluation, and a test with real users.

Thank you. I'm happy to take any questions.

---

## Likely questions and short answers

### About the models
**Q: Which model would you actually pick for the app?**
A: Right now the 1D-TCN: it has the best first guess and it's very fast. The BiGRU is a close second if the app shows a shortlist of suggestions. I'll make the final choice after retraining on real data.

**Q: Why did the graph models and Transformer do worse?**
A: They have the most to learn, and I only had a few training clips per word. They're designed to find relationships between joints and across time, and that needs more examples. With the real data I expect them to improve; that's part of my plan.

**Q: Why did the SVM do so badly when the Random Forest did well?**
A: Both used the same hand-made features. The Random Forest handles many mixed features well with very little data, while the SVM is more sensitive to how features are scaled and tuned. It's a baseline, so I didn't spend much time tuning it.

**Q: What does "attention" mean in the BiGRU?**
A: It lets the model give more weight to the important moments of a sign, for example the instant the hand changes shape, instead of treating every frame equally.

**Q: What's the difference between the ST-GCN and the Adaptive ST-GCN?**
A: The ST-GCN only uses the fixed bone connections of the hand. The adaptive version can learn extra links, for example between two fingertips, and it also gets the speed of each joint, not just its position.

**Q: What does "first guess" and "shortlist" mean?**
A: First guess: the model's top answer was right. Shortlist: the right word was among its top few picks, which is useful if an app shows suggestions.

### About reliability
**Q: Why do lost frames hurt so much?**
A: A sign is only about a second long, so losing frames removes a big part of the movement, sometimes the exact moment that tells two signs apart. I plan to fix it by training with missing frames on purpose and improving gap-filling.

**Q: Did you test the other models for lost frames?**
A: Not yet. I built the reliability test in week five and ran it on the newest model first. It's now set up so every model can be tested the same way, and I'll run it on all of them with the real data.

**Q: What is calibration?**
A: It checks whether the model's confidence is honest: when it says it's very sure, is it actually right that often? Mine matched closely, so the confidence shown in the demo can be trusted.

### About the project
**Q: Why are your results on generated data and not real videos?**
A: I built and debugged the whole pipeline first on clips I generated myself, so every part could be tested end to end quickly. The real WLASL clips are already identified and the pipeline accepts them directly. That switch is my next step.

**Q: Why not just use a video model like I3D? It's more accurate.**
A: Video models need a GPU and process the person's face and surroundings. My goal is real-time recognition on a normal laptop that never stores the video. It's a deliberate trade-off.

**Q: What about facial expressions? They matter in ASL.**
A: True, and that's a limitation. Right now I focus on hands only. MediaPipe can also track face and body points, so it's a possible extension, but it's out of scope for this project.

**Q: How do you handle signers who are left-handed, or who stand closer or further from the camera?**
A: I center everything on the wrist and scale by hand size, so distance and hand size don't matter. During training I also randomly rotate, scale, and jitter the points. Left-handed signing isn't handled yet; mirroring the points left to right is a simple augmentation I can add.

**Q: Can it recognize full sentences?**
A: Not yet. It recognizes one word at a time from about a one-second window. Continuous signing is a much harder problem and beyond this project.

**Q: If you don't know an answer:**
"That's a great question. I haven't tested that yet, but I'd approach it by ..." (then give one sensible idea).

---

## Backup figures: only if someone asks

The slides deliberately avoid percentages. If a grader asks "what was the actual accuracy?", answer honestly with these, and add: *"on the generated practice set, with a small test set, so I treat them as rough."*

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
| Decision time | TCN 5.5 ms per sign; graph model ~1.3 ms |
| Data | 547 real WLASL clips identified; 150 generated clips used so far (90 train / 30 val / 30 test) |
