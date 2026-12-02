# Raid Market Inspector 1.0.0

A Python desktop app for viewing a selected Windows window or
inspecting a saved market screenshot. It uses RapidOCR to extract visible text,
flags text containing "shard", and marks Helmet, Weapon, Gauntlets, Chestplate,
Boots, and Shield as excluded artifacts. It also recognizes the supplied
Common and Uncommon champion names as green-list candidates. OCR associates
each recognized name with the rarity tag beneath it in the same card; only
Common/Uncommon champions and untagged Mystery or Ancient Shards are candidates.
If a champion's rarity is missed in the full-screen OCR, the app retries that
card's rarity area with contrast enhancement and upscaling. It only accepts an
exact rarity word above a confidence threshold; ambiguous text remains
unverified.
Offer costs are associated with their card footer and displayed separately
from status; listings without a detected cost show **Purchased** in the Cost
column. A champion or Mystery Shard is a **VALID TARGET** only when its cost is
numeric and at most 49,000; K/M-suffixed costs, purchased offers, and missing
costs are excluded. The sole exception is an Ancient Shard priced exactly
**200K**. The preview places a bold green **VALID** or red **EXCLUDED** label
over each recognized card. Other text is omitted from the offer list.

## Setup

```powershell
python -m pip install -r requirements.txt
python app.py
```

The app checks for administrator permission at startup and prompts through
Windows UAC to relaunch elevated when needed. If the prompt is cancelled, the
app does not start; if Windows cannot elevate it, an error is shown.

The app automatically selects **Raid: Shadow Legends** on launch when it is
available. Turn **Auto-buy** on to start capture and buying, and off to stop
both. Manual window selection, viewing controls, screenshot loading, analysis,
and window refresh are available by enabling **Debug controls**. The first
analysis may take longer while the OCR model initializes.

## Automatic buying

The app uses Windows Graphics Capture on the selected window, so other windows
can cover it without appearing in the capture. Some games may still block
capture or produce blank frames. Capture and the live preview are limited to
about 15 FPS to reduce frame conversion, scaling, and display work. OCR and
market logic run in a background worker. Auto-buy checks for the next scan
every 250 ms (without overlapping in-progress OCR); passive viewing checks
once per second. ONNX inference uses one inter-op thread and up to four
intra-op threads, scaled to available CPU cores, so analysis does not block the
preview. Turn the **Auto-buy: OFF/ON** toggle on to
start live viewing and continuously buy eligible offers. Turn it off to stop
both buying and vision. Select the **Ancient Shard**, **Mystery Shard**,
**Uncommon**, and **Common** checkboxes to control which offer categories may
be purchased. The purchase summary tracks verified purchases in each category
and silver spent per category, alongside the overall total; purchases whose
cost could not be read are called out separately. Auto-buy only clicks
high-confidence **VALID TARGET** cards. It opens the next card at the center
of its visible VALID banner, verifies that exact offer's confirmation screen,
then clicks **Get**. For champions, verification matches the selected name,
rarity, and exact cost; the Mystery Shard modal must show its centered title,
matching cost, **Cancel**, and a single **Get** button. If the screen is
missing, ambiguous, or OCR fails, the app sends no further click and stops
automation with an error.
Purchase totals and selected categories are saved in the current Windows
user's local application settings and restored on the next launch.
The current operating state appears as a compact badge at the preview's
bottom-right. Hover over the preview for detailed status and diagnostics.

After a champion's Get click, the app verifies the selected champion's title
and the larger gold X at the game panel's top-right (not the inspector's window
controls), then clicks that verified control to return to the Market. When OCR
and the visual match disagree, it uses the gold X's visual bounds. If the
champion screen is still verified on a later scan, it retries
the close click and reports each attempt. It keeps scanning until the same
Market card is explicitly marked **Purchased**. Shard confirmation remains on
the Market and skips the close step. Once verified, auto-buy moves to the next
eligible offer, visiting offers vertically within each column before moving to
the next column. If a purchase is not confirmed, it waits for another scan and
sends no unrelated click. While confirmation is being checked, unrelated text
is not listed as an excluded Market offer; the selected offer remains marked
**VERIFYING**. If full-frame OCR misses the selected champion's name, the app
retries OCR on overlapping, half-width title-area crops at twice their captured
size, with contrast enhancement. This keeps the retry focused rather than
enlarging most of the full screen. The preview's verification banner stays at
the bottom so it does not obscure the champion's title. Raid remains in the
foreground after a click; use **Alt+Tab** to return to the inspector.
Champion matching ignores trailing level text such as `Lvl. 1`, including the
star icon shown beside the confirmation-screen title.

When no offers in the selected categories remain on the verified Market,
Auto-buy pauses capture until the visible Market refresh timer elapses, then
restarts capture if Auto-buy remains on. If selected-category offers remain
but none are buyable, it keeps checking for 15 seconds; if no buyable offer
appears, capture and scanning pause for 15 minutes before resuming. Uncertain
offer eligibility or purchase state keeps scanning active. Turning Auto-buy
off cancels either pause.

Clicks are sent to the selected Raid window, not to the inspector preview. The
app foregrounds Raid, then positions and verifies the cursor at the target
immediately before sending client-area mouse-move,
button-down, and button-up messages with a 50 ms hold. The verified champion
close X instead receives a real OS mouse-button press and release at the
verified on-screen cursor position, so Windows performs normal hit-testing.
Neither method proves the game processed the click. Focusing Raid does not
generate a mouse click.
Captured-frame coordinates are mapped against Raid's
window and client bounds before the target click, and the
top header remains blocked to protect Refresh. For testing, the Market heading
is not required if the scan still confidently identifies an eligible offer
with its matching rarity and cost.
Raid can be focused through the Windows API even in borderless mode; if Windows
cannot confirm Raid is foreground, no target click is sent. Screenshots, other
windows, OCR failures, and targets with uncertain
name, rarity, or cost still fail closed; other pages are shown with a red X.
Review each live view; the app also reads the silver balance and refresh
countdown.
The persistent **Input diagnostics** line records the attempted target,
captured-frame point, selected Raid window handle, verified cursor position,
and any Windows input or focus error. After Get, it explicitly says when no
champion-close click has been sent yet; failed close verification reports why.
The app also retries OCR on a magnified top-right crop when full-frame OCR
misses the champion's close X, then checks for the gold X icon itself in the
same upper-right region. The purchase status distinguishes an unverified close
X from a verified X click pending. It verifies the cursor reaches the target
before sending the button click; a Windows-accepted click still does not prove
that the game processed it.
The **Target verification** line reports which champion detail (name, rarity,
Get button, or cost) is missing when a confirmation screen cannot be verified.
These safeguards reduce risk but do not guarantee that OCR or game behavior is
correct, so supervise every step.

Run the unit tests with:

```powershell
python -m unittest discover -s tests
```
