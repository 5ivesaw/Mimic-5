Mimic-5 on Windows
==================

1. Unzip this folder anywhere you like (for example C:\Tools\Mimic-5). No installer, no admin rights.
2. Install the free virtual audio cable ONCE (see first-run-vbcable.md). It is the "microphone" that
   Discord / your game will hear. Mimic-5 never downloads or installs drivers by itself.
3. Double-click  mimic5-gui.exe.

   * "Windows protected your PC" (SmartScreen): the program is not code-signed (signing costs money and this is a
     hobby project). Click "More info" -> "Run anyway". The source code and the build logs are public.
   * The first start loads the speech model (a few seconds).

In Discord / your game
----------------------
* Input device / microphone:  "CABLE Output (VB-Audio Virtual Cable)"
* Output device (what you hear): leave it as it is. Mimic-5 listens to your normal speakers / headphones.

Quick-type pill
---------------
Press Ctrl+Alt+Space (change it in Setup) to pop up the small round text box. Type, press Enter, done.
Use the pin button to keep it on screen. Games must run in "Borderless / Windowed" mode for the pill to appear
on top of them (true exclusive fullscreen hides every other window; that is a Windows rule, not a Mimic-5 one).

Command line
------------
Open a terminal in this folder:
    mimic5.exe doctor            check audio devices and models
    mimic5.exe say hello there   speak a sentence
    mimic5.exe --help            everything else

Where things are stored
-----------------------
Settings:   %APPDATA%\Mimic-5
Clip bank:  %LOCALAPPDATA%\Mimic-5   (hard-capped, 200 MB by default; change it in Setup)
Delete those two folders to remove every trace.

Be kind: only record people who know about it, follow the rules of the game or service you use it in, and never use
it to deceive or harass anyone.
