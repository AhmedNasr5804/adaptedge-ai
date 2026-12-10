# AdaptEdge AI: English narration
# Every number is taken from outputs/eval/summary.json (sealed test, policy v1) or from the live
# demo traces captured during recording (video/raw/tour_traces.json).

## hook | Edge inspection has to decide fast
A camera on a production line has a few milliseconds per board: pass it, or flag it.
The lighting changes, lenses get dirty, and the same small computer is busy with other jobs.
A single fixed model can't cover all of that. Either it's slow on every board, or it misses defects
when the image gets worse.

## idea | The model is a tool. The agent decides.
AdaptEdge AI treats each model as a tool and lets an agent choose. It has four real ONNX tools:
a fast MobileNet, an INT8 copy, a contrast-enhanced path, and a high-resolution ResNet.
For every board, the agent measures image quality and CPU load. Learned predictors estimate each
tool's risk and latency. It picks the cheapest tool that meets both the deadline and the risk limit,
checks the result, and when nothing is good enough, it hands the board to a person.

## normal | A clean board, a fast decision
This is a real board from our validation split, and everything runs live in the browser.
Before any model runs, the agent scores all four tools: the chance of missing a defect,
the chance of rejecting a good board, and the 95th-percentile latency.
The fast MobileNet is the cheapest option inside every limit, so it is selected.
It is confident, and the verdict is PASS. Every step is written to a decision trace with reason codes.

## lowlight | Low light: one bounded retry
Now the light drops to forty percent. The agent sees the brightness fall.
It still tries the fast model first, but the score lands in the uncertain band, so it does not guess.
It retries once with a different tool: the contrast-enhanced path, which restores the image with CLAHE.
That result is confident, and the board passes. One retry at most, never a loop.

## contention | CPU load: forecast, then choose
Now the deadline is three hundred milliseconds and the CPU is idle, so every tool fits.
Next we feed the planner the heavy CPU load recorded on our profiling machine.
That input is replayed, so the page marks it as simulated.
The latency forecast for the ResNet jumps above one and a half seconds, and the enhanced path no longer fits.
The agent drops both and keeps the fast model, which still meets the deadline.

## review | Weak evidence goes to a person
This defective board is shown under blur and low light together, a combination never seen in profiling.
The fast and enhanced tools are excluded because their predicted miss risk is above the two percent limit.
The ResNet does not fit the deadline, and the INT8 copy would reject too many good boards.
A human review costs less than any option left, so the agent asks a person, and explains why in English and Arabic.
The explanation is filled in from the decision trace, so it cannot change the verdict or invent a number.

## line | A production line: three paths
Here is the same agent on a production line. Ten validation boards ride the belt into the inspection station.
For each board, the agent runs a real inspection, live in the browser, and its verdict sets the diverter:
clear boards go straight on, defects go to the reject bin, and uncertain boards go to a person.
The belt is animation. Every decision on it is real.

## results | Measured once, on a sealed test split
We froze the policy, then ran the sealed test split once: 166 boards, 15 of them defective,
seven visual conditions and two CPU loads. Always using the fast model let 20 percent of defective boards through.
Always using the high-resolution ResNet let 31 percent through. AdaptEdge let 6.7 percent through,
and all of that was one board the fast model confidently calls normal. The price is human review for about
30 percent of boards. With 15 defective boards, the intervals are wide. After the test we found a latency-table bug;
this demo runs the fixed version, checked on validation data only.

## close | Research prototype. Humans stay responsible.
AdaptEdge AI is a research prototype, and people stay responsible for production decisions.
Every number in this video comes from a logged run. Next, we want quantization-aware training,
more product types, and a real camera line. From Ahmed Nasr, Youssef Allam and Omar Tamer,
supervised by Doctor Mohamed Tolba: thank you.
