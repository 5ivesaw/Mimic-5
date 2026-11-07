# Integrations: games, mods, scripts

There are two ways in, and they combine.

## A. The virtual microphone (works with everything)

Select **Mimic-5 Microphone** (Linux) or **CABLE Output** (Windows) as the microphone in the app or game. Done. No cooperation from the game is needed, so it works with
Discord, Mumble, TeamSpeak, VRChat, proximity-chat shooters, Minecraft voice-chat mods, OBS, and so on.

## B. The UDP control port (for typing from somewhere else)

Mimic-5 listens on `127.0.0.1:47770` (`control.host`, `control.port`). One UDP datagram is one command; the answer is one JSON datagram.
Nothing outside your machine can reach it.

### Commands

| Datagram | Meaning |
|---|---|
| `hello there` | speak it (plain text is `say`) |
| `say hello there` | the same, explicit |
| `mode chaos` | `natural` · `mimic` · `chaos` · `low` · `high` · `random` |
| `speaker voice 2` | target voice for `mimic` mode (empty = last speaker) |
| `interrupt` | stop talking now |
| `ptt down` / `ptt up` | push-to-talk puppet mode (needs `mimic5 daemon --puppet`) |
| `pause` / `resume` | stop / start learning |
| `stats` / `ping` | status as JSON |
| `pill toggle` / `pill show` / `pill hide` | the quick-type pill (GUI running) |
| `show` / `quit` | raise or close the app (GUI running) |

JSON works too, and is the way to pass options:

```json
{"cmd": "say", "text": "watch your back", "mode": "mimic", "speaker": "voice 2", "token": "…"}
```

A `say` reply looks like:

```json
{"ok": true, "text": "watch your back", "mode": "natural", "coverage": 0.8, "usable": 1.0, "duration": 1.4, "ms": 7.2, "missing": ["watch"], "plan": "\"your\"(voice 1) + \"back\"(voice 2)", "played": true}
```

### Safety knobs

* `control.token`: when set, every datagram must carry `"token"` (JSON) or the command is refused. Use it if other software on the machine is not trusted.
* `control.rate_limit_per_s = 6`: `say` is rate-limited; `control.max_chars = 400` caps the length of a sentence.

### Examples

```bash
# shell (netcat)
echo "hello there" | nc -u -w1 127.0.0.1 47770

# the bundled client (same thing, with nicer errors)
mimic5 say "hello there"
```

```python
import json, socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1)
s.sendto(json.dumps({"cmd": "say", "text": "hi", "mode": "chaos"}).encode(), ("127.0.0.1", 47770))
print(s.recvfrom(65535)[0].decode())
```

```javascript
// Node
require("dgram").createSocket("udp4").send("hello there", 47770, "127.0.0.1");
```

```java
// Java (what a Minecraft mod would do)
try (DatagramSocket sock = new DatagramSocket()) {
    byte[] data = message.getBytes(StandardCharsets.UTF_8);
    sock.send(new DatagramPacket(data, data.length, InetAddress.getLoopbackAddress(), 47770));
}
```

## C. No mod needed: follow the chat log

`mimic5 bridge` follows a file (or stdin) and speaks every line that matches a regular expression. The named group `text` (or group 1) is what is spoken.

```bash
# Minecraft (Java): speak what you type in chat, i.e. your own lines only
mimic5 bridge ~/.minecraft/logs/latest.log --pattern '\]: <YourName> (?P<text>.*)$'

# anything that prints lines
some-chat-client | mimic5 bridge stdin --pattern '^me: (?P<text>.*)$'
```

Minecraft only writes its log in bursts, so expect a delay of up to a second or two. A real mod (Fabric / Forge) that hooks the chat-send event and
sends the datagram above would be instant; **no such mod is included, and none has been tested**. The protocol above is everything it would need.

## D. Stream Deck, AutoHotkey, OBS

Anything that can run a command or send a UDP packet works: map a button to `mimic5 say "good game"`, or to `mimic5 quick` to bring up the pill.
