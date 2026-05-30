# Local voice assets

Put private voice-clone assets here when using the `my-voice` profile locally:

- `my-voice.wav`
- `reference.txt`

These files are ignored by git and should not be committed to a public repo.

You can also run:

```bash
qtts seed my-voices
```

Then edit `~/.config/qtts/voices/my-voices.json` and place private assets under
`~/.config/qtts/assets/voices/`.
