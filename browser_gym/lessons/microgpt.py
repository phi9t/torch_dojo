"""Install the working decoder in the live notebook without shadowing learner functions."""

from pathlib import Path
from textwrap import dedent


_SCRUBBER = """
<script>
(() => {
  const panel = document.getElementById("PANEL_ID");
  if (!panel || panel.dataset.ready) return;
  const frames = JSON.parse(panel.querySelector("[data-frames]").textContent);
  const slider = panel.querySelector("input");
  const text = (selector, value) => { panel.querySelector(selector).textContent = value; };
  function render() {
    const step = Number(slider.value);
    const frame = frames[step];
    text("[data-step]", step);
    text("[data-loss]", frame.loss.toFixed(4));
    for (const [j, row] of frame.probes.entries()) {
      const node = panel.querySelectorAll("[data-probe]")[j];
      const target = [2, 1][j];
      const best = row.indexOf(Math.max(...row));
      node.querySelector("strong").textContent = "ABC"[best];
      node.querySelector("output").textContent = (row[target] * 100).toFixed(1) + "%";
      node.querySelector("meter").value = row[target];
    }
    const cursor = panel.querySelector("circle");
    cursor.setAttribute("cx", frame.x);
    cursor.setAttribute("cy", frame.y);
  }
  slider.addEventListener("input", render);
  panel.dataset.ready = "1";
})();
</script>
"""


def cells(exercise_id: str) -> list[dict]:
    lab = Path(__file__).resolve().parents[1] / "labs" / "microgpt"
    # The explorer and fresh worker run the same sources. Keep the learner's
    # answer globals separate so running Explore cannot replace their functions.
    model_code = (lab / "model.py").read_text()
    reference_code = (lab / "reference.py").read_text()
    source = (
        "_microgpt = {'__name__': '_microgpt_explorer'}\n"
        + f"_microgpt_model_source = {model_code!r}\n"
        + "exec(_microgpt_model_source, _microgpt)\n"
        + f"exec({reference_code!r}, _microgpt)\n"
        + f"_microgpt_scrubber = {_SCRUBBER!r}\n"
        + dedent('''
        def play_microgpt(hooks=None, steps=40, learning_rate=.06, prompt="BA", new_tokens=8, seed=4):
            """Run in Scratch. hooks maps checkpoint function names to your functions."""
            global _microgpt_run
            from IPython.display import HTML, display
            from html import escape
            import json
            from uuid import uuid4
            names = ("next_token_pairs", "causal_weights", "token_loss", "softmax_vjp",
                     "sgd_step", "greedy_decode")
            active = {name: _microgpt[name] for name in names}
            custom = {} if hooks is None else dict(hooks)
            if set(custom) - set(active):
                raise ValueError("Choose a training or decoding hook: " + ", ".join(names))
            active.update(custom)
            alphabet = "ABC"
            ids = [alphabet.index(token) for token in prompt]
            result = _microgpt["experiment"](active, steps, learning_rate, seed, ids, new_tokens)
            generated = "".join(alphabet[token] for token in result["ids"])
            losses = result["losses"]
            lo, hi = min(losses), max(losses)
            frames = []
            for i, (loss, probes) in enumerate(zip(losses, result["probe_history"])):
                frames.append({"loss": loss, "probes": probes, "x": 4 + 312*i/max(1,steps),
                               "y": 54 - 50*(loss-lo)/max(1e-12,hi-lo)})
            points = " ".join(f"{frame['x']:.2f},{frame['y']:.2f}" for frame in frames)
            final = frames[-1]
            rows = []
            for prefix, probs, target in zip(("BA", "CA"), final["probes"], (2, 1)):
                rows.append(f"""<tr data-probe><th scope="row"><code>{prefix}</code></th>
                  <td><strong>{alphabet[probs.index(max(probs))]}</strong></td>
                  <td><meter min="0" max="1" value="{probs[target]}" aria-label="Probability of {alphabet[target]}"></meter>
                  <output>{probs[target]:.1%}</output> for {alphabet[target]}</td></tr>""")
            panel_id = "microgpt-" + uuid4().hex
            desc = "Your functions: " + ", ".join(sorted(custom)) if custom else "Running reference components"
            display(HTML(f"""
            <section id="{panel_id}" aria-label="MicroGPT training result">
              <h3>Continue the cycle A B A C</h3>
              <p>After {steps} updates, prompt <code>{escape(prompt)}</code> continues as
              <strong><code>{escape(generated[len(prompt):]) or "∅"}</code></strong>.</p>
              <label>Training update <output data-step>{steps}</output> of {steps}<br>
                <input type="range" min="0" max="{steps}" value="{steps}"
                       style="width:min(100%,320px);accent-color:var(--dojo-accent,currentColor)"
                       aria-label="Training update"></label>
              <br><svg width="320" style="max-width:100%" height="60" viewBox="0 0 320 60" role="img"
                   aria-label="Mean training loss over {steps} updates">
                <polyline points="{points}" stroke="currentColor" stroke-width="2.5" fill="none"/>
                <circle cx="{final['x']}" cy="{final['y']}" r="3.5" fill="currentColor"/>
              </svg>
              <p>Mean token loss <output data-loss>{losses[-1]:.4f}</output>.
                 {escape(desc)}.</p>
              <table><caption>Both prompts end in A. Which letter does the model predict?</caption>
                <thead><tr><th>Prompt</th><th>Prediction</th><th>Correct token probability</th></tr></thead>
                <tbody>{''.join(rows)}</tbody></table>
              <p>Try <code>play_microgpt(prompt='CA', steps=0)</code> in Scratch, then try
              <code>steps=40</code>. To train with your own checkpoint, run your answer and use
              <code>play_microgpt({{'sgd_step': sgd_step}})</code>.</p>
              <details><summary>Read the NumPy decoder</summary>
                <pre style="max-height:24rem;overflow:auto"><code>{escape(_microgpt_model_source)}</code></pre>
              </details>
              <script data-frames type="application/json">{json.dumps(frames, allow_nan=False)}</script>
            </section>""" + _microgpt_scrubber.replace("PANEL_ID", panel_id)))
            # Keep the full loss history and trained arrays available for inspection.
            _microgpt_run = result

        play_microgpt()
        ''').lstrip()
    )
    return [{"cell_type": "code", "execution_count": None, "outputs": [],
             "metadata": {"dojo": {"exercise_id": exercise_id, "role": "exploration"}},
             "source": source.splitlines(keepends=True)}]
