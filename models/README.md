# Models

Drop a trained model here as `default.json` and run `npm run build` to bundle it
into `train.html`. It is then used as the starting point whenever the browser
has no saved default.

`train.html` can also save a default directly in the browser:

- **Make default** stores the current best model in IndexedDB (localStorage
  fallback) for future runs on this browser/profile.
- **Use file…** loads a downloaded `model.json` and saves it the same way.
- **Forget** clears the browser-saved default (and falls back to the bundled one).

Downloaded models are in the format read by `src/ai/nn.js`.
