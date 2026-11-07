# One-time setup: the virtual microphone (Windows)

Windows has no built-in "virtual microphone". Mimic-5 plays its voice into a **virtual audio cable**, and Discord / your
game reads that cable as if it were a real microphone. The cable is a tiny free driver from VB-Audio.

## Steps

1. Download **VB-CABLE** from <https://vb-audio.com/Cable/> (the *Driver Pack*, free, donationware).
2. Unzip it, right-click `VBCABLE_Setup_x64.exe` and choose **Run as administrator**, then **Install Driver**.
3. Restart Windows (the driver asks you to).
4. Start Mimic-5 and open **Setup -> Run audio check**. You should see a tick next to *virtual microphone*
   (`CABLE Input (VB-Audio Virtual Cable)`).
5. In Discord: **User Settings -> Voice & Video -> Input Device -> `CABLE Output (VB-Audio Virtual Cable)`**.
   Turn off *Automatic input sensitivity* if the first word gets clipped, and set Noise Suppression to *None*
   (it can eat the stitched voice).
6. In a game with its own voice chat, pick the same `CABLE Output` as the microphone.

## How the routing works

```
 game / voice chat  --->  your normal speakers  --->  you hear it
                              |
                         (loopback copy)
                              v
                          Mimic-5  --- learns words, stores clips
                              |
              you type a sentence in the pill
                              v
                      "CABLE Input"  (Mimic-5 plays here)
                              |
                     "CABLE Output"  <---  Discord / game microphone
```

While Mimic-5 is speaking it stops listening, so it never learns from its own voice.

## Not working?

* `mimic5.exe doctor` prints what it sees.
* No tick for *virtual microphone*: restart Windows once after installing the cable.
* Others cannot hear you: make sure Discord's *input* is `CABLE Output`, not `CABLE Input`.
* You hear yourself twice: in Windows Sound settings -> Recording -> `CABLE Output` -> Properties -> Listen,
  make sure *Listen to this device* is **off**.
* Another virtual-cable product (Voicemeeter, VAC) works too: set `audio.output_sink = "your device name"` in the config
  (`mimic5 config path` shows where it is).
