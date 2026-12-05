# Bench test before electrodes

Work through these in order and stop at the first failure. Every step before 8 runs
with USB plugged in and the bench supply on J101. **Never connect a person to the board
while USB, the bench supply or the function generator is attached.**

## Equipment

| Item | Use |
|---|---|
| Agilent E3633A | Stands in for the battery on J101 |
| Agilent 33120A | Test signal into the electrode inputs, through a divider |
| Multimeter | Short checks and DC voltages |
| JST PH 2-pin lead (2.0 mm pitch) | Supply to J101; don't clip probes onto the connector |
| 100 kΩ and 100 Ω, 1 % | Divider, 1001 : 1 |
| Breadboard, Dupont female jumpers | The electrode headers J1–J6 are 0.025" square posts |
| BNC-to-clip lead | Generator to breadboard |

Install the host software once: `cd host`, then `pip install -e .[bench]`.

Header map (from the analog netlist; check it against the silkscreen):

| Header | ch0 | ch1 | ch2 | ch3 | Reference | DRL |
|---|---|---|---|---|---|---|
| | J5 | J1 | J2 | J3 | J4 | J6 |

Board 1: the header silkscreened "channel 1" is J5, i.e. scope ch0.

## 0. Before power

1. Look for solder bridges, especially on U1–U4 (INA333, MSOP-8), U5 (ADC) and U6 (MCP6002).
   Check pin 1 orientation on each.
2. Meter, ohms, board unpowered:
   - J101 + to GND: not a short. The reading may climb as capacitors charge.
   - Analog 3.3 V (U101 pin 5) to GND: not a short.
3. Check that the lead's red wire lands on J101 + (silkscreen). Q101 protects against
   reversal, but don't test it.

## 1. Supply only

Set the E3633A **with its output off**:

- 8 V / 20 A range
- Voltage 3.80 V
- Current limit 0.150 A. The supply can deliver 20 A, so this limit matters.
- Over-voltage protection 4.5 V
- Leave the green chassis-ground terminal unconnected. The output must float.

Connect to J101 with SW101 off. Turn the output on, then SW101 on.

| Check | Pass |
|---|---|
| XIAO LED | Short blue blink every 2 s (advertising) |
| Supply current | A few mA, well under 20 mA. The analog side stays off until a stream starts |
| CC indicator | Off. If the supply is current-limiting, turn it off and look for a short |

## 2. USB

Plug the XIAO's USB-C into the laptop. If the board has never been flashed, run
`pio run -t upload` from `firmware/`.

With JP1 bridged, the XIAO's charger treats the supply as a battery. Most bench supplies
can't absorb current, so the display may creep toward 4.2 V and show about 0 mA. That
is expected and safe below the 4.5 V over-voltage limit.

## 3. Link and ADC

```
python -m ssvep_host.scope
```

The window shows a 30 s rolling view of ch0–ch4 and the EEG spectrum, unfiltered. A
table gives DC, rms, peak frequency and amplitude per channel. The status bar along the
bottom should show:

| Item | Pass |
|---|---|
| ADC | `0x28xx`. `0xFF28` means the analog rail isn't up |
| Rate | 488.28 SPS |
| State | streaming, LED blinking green quickly |
| dropped / CRC errors | 0 / 0, and staying there |
| battery | Within about 0.1 V of the supply's display |

Leave the scope running for step 4. The analog rail is on only while streaming.

## 4. DC voltages (meter, scope streaming)

Black lead on GND (J101 −, i.e. the supply's − clip). Where a resistor pad carries the same
net, probe that instead of an IC pin: the MSOP pins are 0.65 mm apart and easy to short.

| Point | Easier pad | Expect |
|---|---|---|
| J101 + | | Supply voltage |
| U101 pin 3 (EN, from XIAO D4) | | 3.3 V while streaming, 0 V when stopped |
| U101 pin 5 (analog 3.3 V) | | 3.25–3.35 V |
| XIAO D3 (8 MHz CLKIN) | | About 1.6 V: a meter shows a running 3.3 V clock as its average. 0 V means no clock |
| U6 pin 8 (op-amp supply) | | 3.3 V |
| U6 pin 5 (vref divider) | R25/R26 junction | 1.65 V; the meter loads the 150 kΩ divider, so 1.62–1.65 V |
| U6 pin 7 (vref buffer out) | R35 either side | 1.65 V |
| vref at the INAs | R4, R9, R16 or R18 pin 1 | 1.65 V |
| U1–U4 pin 7 (INA supply) | | 3.3 V |
| U1–U4 pin 5 (INA REF) | | 1.65 V |
| U1–U4 pin 6 (INA output) | R27, R29, R31, R33 pin 1 (ch0–ch3) | 1.65 V ± about 0.1 V |
| INA + input | R4, R9, R16, R18 pin 2 | About 1.5 V: biased through 1 MΩ, which the meter's 10 MΩ pulls down |

In the scope, the DC column for ch0–ch3 should read within a few tens of mV of 0, and
no channel should be marked FLAT.

**Board 1 stops here.** It reads +63 mV with almost no noise, which fits vref *and* the
INA outputs both sitting near 0 V:
- **vref near 0:** check U6 orientation and soldering, the R25/R26 divider and R35.
- **vref good but INA pin 6 near 0:** check that INA's orientation, pin 7 supply and
  gain resistors.

## 5. ADC self-test

Close the scope, then:

```
python -m ssvep_host.bench selftest
```

Pass values are in [bringup.md](bringup.md): ±153–160 mV test signal; shorted inputs under
0.3 mV offset and about 3 µV rms.

## 6. Front end with the function generator

### Wiring

```
 33120A out ──[100 kΩ]──┬──────── A ── J1, J2, J3, J5   (all channels in parallel)
                        │
                     [100 Ω]
                        │
 33120A GND ────────────┴──────── B ── J4 (reference) and J101 − (board GND)
                                       J6 (DRL) not connected
```

Input at the electrodes = generator Vpp × 100 / 100 100 (use your measured resistances).
1.00 Vpp from the generator gives 1.0 mVpp at the inputs.

Every header must be connected to A or B. The 33120A's ground is mains earth, so B has to
go to board GND as well as J4. Otherwise the earth-to-board hum lands on the inputs:
- **Open headers:** each one picks up a fraction of that hum through its 10 nF cap to the
  reference.
- **J4 floating:** the driven channel sees nearly all of it and clips.

### 33120A settings

- **Output termination:** HIGH Z. Menu (Shift + Enter) → D: SYS MENU → 1: OUT TERM →
  HIGH Z. In the default 50 Ω mode, the real output into the divider is twice the
  displayed amplitude.
- **Offset:** 0 V. The board's coupling capacitors block DC anyway.
- **Minimum output:** 100 mVpp in HIGH Z, i.e. 0.1 mVpp at the inputs.

### Mains hum

Run the laptop on battery, with the charger unplugged. With B on board GND, 60 Hz should
be under about 20 µV at the electrode. More than that usually means a jumper has slipped
off a post.

### a. Gain

Generator 10 Hz sine, 1.00 Vpp:

```
python -m ssvep_host.scope --freq 10 --vin-mvpp 1.0
```

| Check | Pass |
|---|---|
| Traces | Clean sine on ch0–ch3, about ±500 µV at the electrode; ch4 flat |
| gain column | About 495 (501 × 0.989 filter loss at 10 Hz), 470–520 |
| Channel to channel | Within about 3 % |
| Spectrum | One peak at 10 Hz, far above the floor |

To check each channel on its own, move the A lead to one header at a time. Only that
channel should show the sine.

### b. Frequency response

Restart the scope without `--freq` so it follows the strongest tone:

```
python -m ssvep_host.scope --vin-mvpp 1.0
```

Step the generator through the frequencies below. Wait about 10 s at each one; the
readout uses the last 10 s.

| Hz | 0.5 | 1 | 2 | 5 | 10 | 20 | 40 | 60 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Expected gain | 214 | 344 | 442 | 489 | 495 | 490 | 460 | 417 | 366 | 262 | 173 | 106 |

The low end is the 0.15 µF / 1 MΩ input coupling (−3 dB at 1.06 Hz). The high end is
the output RC filter (−3 dB at 120 Hz) times the ADC's own sinc3 filter. Within about
10 % of the table is a pass. Stay below 244 Hz, half the sample rate.

For a visual check, set the 33120A to a log sweep from 0.5 to 200 Hz over 30 s. The
trace envelope in the 30 s window then draws the response curve.

### c. Clipping

At 10 Hz, try 2, 4, 4.5 and 5 Vpp from the generator.

| Amplitude | Pass |
|---|---|
| Up to about 4.5 mVpp at the inputs | Gain stays the same |
| Above about 4.8 mVpp | The ADC reaches ±1.2 V; the table shows CLIP and the spectrum grows odd harmonics |

### d. Noise floor

Disconnect the generator and short node A to node B.

| Check | Pass |
|---|---|
| rms column | About 0.5–1.5 µV at the electrode |
| Spectrum | Flat, apart from possibly a small 60 Hz spike |

Over about 3 µV means a noisy part or pickup.

### e. Reference input

Swap the roles: **A → J4**; **B → J1, J2, J3, J5 and J101 −**. Generator 10 Hz, 1.00 Vpp.

```
python -m ssvep_host.scope --freq 10 --vin-mvpp 1.0
```

The reference feeds the − input of all four INAs, through R1, C2 and R2. Every channel
should show the sine with a gain of about 495, inverted (the gain column shows magnitude
only). If every channel reads near 0, the reference path is open.

### f. Common-mode rejection and DRL

**A → J1, J2, J3, J4, J5** (all five inputs); **B → J101 −**; J6 open. The same signal now
reaches every input, so an ideal amplifier outputs nothing. Generator **30 Hz, 10 Vpp**, which
puts 10 mVpp on the inputs.

```
python -m ssvep_host.scope --freq 30 --vin-mvpp 10
```

| Check | Pass |
|---|---|
| gain column (common-mode gain) | Under about 2 on each channel, i.e. CMRR over 48 dB. Limited by the coupling-cap tolerance |
| A channel reading about 495 | Its input, or the reference, isn't connected |

DRL, with the same wiring: meter on AC volts, black on GND, red on either end of R24 (the
U6 end is the op-amp output and reads truer). The DRL inverts the inputs' common mode
with a gain of about 100, rolling off above 16 Hz. About 48 at 30 Hz.

| Generator | Expect at R24 |
|---|---|
| Off, or minimum amplitude | Near 0 V AC |
| 30 Hz, 10 Vpp | About 0.17 V rms (0.48 Vpp). Use 40 Hz, about 0.13 V rms, if the meter is unsure at 30 Hz |
| DC volts, any time | About 1.65 V. Near 0 or 3.3 V means U6A is saturated |

## 7. Touch

Remove the breadboard. Run `python -m ssvep_host.bench touch` and touch one input at a time.
That channel's 60 Hz should rise by orders of magnitude and drop when you let go. The
scope shows the same thing live in the spectrum.

## 8. Battery-only and BLE

1. Unplug USB, keeping the supply on J101 at 3.80 V.
2. Run `python -m ssvep_host.scope --ble --freq 10 --vin-mvpp 1.0` with the generator
   wiring from step 6.
3. **Current:** read it on the E3633A while streaming. It should be well under 60 mA,
   the design worst case.
4. **Low-battery behaviour:** lower the supply to 3.6, 3.5, 3.4, 3.35 and 3.3 V.
   - Gain and DC should not change down to about 3.4 V.
   - Below about 3.35 V the analog LDO drops out; note where the readings start to move.
   - Don't go below 3.3 V.
5. **Stability:** back at 3.8 V, stream for 10 minutes. dropped should stay 0.
6. **Real cell:** swap the supply for a charged protected cell. Stream 1 minute over BLE
   and check the battery reading.

## 9. Photodiode

In the control window (`python -m ssvep_host`), run Calibrate photodiode with the sensor on
the sync patch. White should read well above black, and below 1.1 V.

## Before electrodes

- Steps 1–9 pass.
- USB unplugged, and the scope's status bar doesn't say USB POWER.
- Powered from the cell, never from the bench supply.
- Generator and breadboard removed.

First checks on the head, over BLE:
- **Blinks and jaw clench:** large, obvious artefacts.
- **Eyes closed:** the spectrum grows a bump at 8–12 Hz (alpha) on the occipital channels.
