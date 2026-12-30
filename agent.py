"""Data analyst agent: the model writes Python, a sandbox process runs it, results go back to the model."""
import contextlib
import io
import json
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading
import re
import traceback

MAX_OUTPUT = 3000  # characters of output sent back to the model

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Run Python code. A pandas DataFrame `df` is loaded. Variables persist between calls. "
                       "Use print() to see results. Matplotlib figures are saved automatically.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code to run"}},
            "required": ["code"],
        },
    },
}]

SYSTEM = """You are a careful data analyst working in a Python sandbox.
A pandas DataFrame named `df` is already loaded. pd, np, plt and sns are imported.
Work in small steps: inspect the data before drawing conclusions.
Before each code run, write one short sentence saying what you will check.
For charts use matplotlib or seaborn, give each chart a title, and do not call plt.show().
If your code fails, read the error and fix it.
You have at most {max_steps} code runs.
When you are done, reply WITHOUT running code, with a short report in English Markdown:
the answer, the key numbers, what each chart shows, and any caveats about the data."""

FALLBACK_RULE = "\nTo run code, write exactly one ```python code block and nothing after it. I will reply with the output."


# ---------- Sandbox: a separate process that keeps variables between runs ----------
# The worker is this same file started as "python agent.py --worker".
# It talks over its stdin/stdout with pickle; the user's prints are captured separately.

def _worker_main():
    proto_out = os.fdopen(os.dup(1), "wb")   # private channel back to the app
    os.dup2(2, 1)                           # stray low-level writes go to stderr, not the channel
    proto_in = sys.stdin.buffer

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    df = pickle.load(proto_in)
    namespace = {"df": df, "pd": pd, "np": np, "plt": plt, "sns": sns}
    while True:
        try:
            code = pickle.load(proto_in)
        except EOFError:
            return
        if code is None:
            return
        plt.close("all")
        buffer, status = io.StringIO(), "OK"
        try:
            with contextlib.redirect_stdout(buffer):
                exec(code, namespace)
        except BaseException:
            lines = traceback.format_exc().strip().splitlines()
            buffer.write("\nERROR:\n" + "\n".join(lines[-6:]))
            status = "ERROR"
        charts = []
        for num in plt.get_fignums():
            png = io.BytesIO()
            plt.figure(num).savefig(png, format="png", dpi=120, bbox_inches="tight")
            charts.append(png.getvalue())
        plt.close("all")
        pickle.dump((status, buffer.getvalue(), charts), proto_out)
        proto_out.flush()


class Sandbox:
    """Runs code in a child process, so a slow or crashing run can be stopped without touching the app."""

    def __init__(self, df, time_limit=60):
        self.df, self.time_limit = df, time_limit
        self._start()

    def _start(self):
        # Clean environment and a scratch folder, so the model's code doesn't see the app's secrets in env vars.
        workdir = tempfile.mkdtemp(prefix="agent_")
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "LANG") if k in os.environ}
        env.update(HOME=workdir, MPLCONFIGDIR=workdir, PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=workdir, env=env)
        self.results = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.results), daemon=True).start()
        self._send(self.df)

    @staticmethod
    def _read(proc, results):
        while True:
            try:
                results.put(pickle.load(proc.stdout))
            except Exception:
                results.put(None)  # worker died
                return

    def _send(self, obj):
        pickle.dump(obj, self.proc.stdin)
        self.proc.stdin.flush()

    def run(self, code):
        try:
            self._send(code)
            reply = self.results.get(timeout=self.time_limit)
            if reply is None:
                raise EOFError
            status, out, charts = reply
        except (queue.Empty, EOFError, OSError) as e:
            self.proc.kill()
            self._start()
            reason = f"took longer than {self.time_limit} seconds" if isinstance(e, queue.Empty) else "crashed"
            status, out, charts = "ERROR", f"The code {reason} and was stopped. Variables were reset; df is reloaded.", []

        text = out.strip() or "(no output; use print() to see values)"
        if charts:
            text += f"\n[{len(charts)} chart(s) saved]"
        if len(text) > MAX_OUTPUT:
            text = text[:MAX_OUTPUT] + "\n...[output truncated]"
        return f"{status}\n{text}", charts

    def close(self):
        try:
            self._send(None)
            self.proc.wait(2)
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.kill()


# ---------- Agent loop ----------

def _data_summary(df, name):
    return (f"Dataset: {name}, {df.shape[0]} rows x {df.shape[1]} columns\n"
            f"Columns and types:\n{df.dtypes.to_string()}\n\nFirst rows:\n{df.head().to_string()}")


def _extract_code(text):
    match = re.search(r"```python\s*\n(.*?)```", text or "", re.S)
    return match.group(1) if match else None


def run_agent(client, model, df, question, data_name="data", max_steps=6, thinking=False, time_limit=60):
    """Yields events: {"type": "info"|"step"|"report", ...}. The last event is always the report."""

    def call(messages, use_tools):
        kwargs = dict(model=model, messages=messages, temperature=1.0, top_p=0.95, max_tokens=8000,
                      extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})
        if use_tools:
            kwargs["tools"] = TOOLS
        return client.chat.completions.create(**kwargs).choices[0].message

    messages = [{"role": "system", "content": SYSTEM.format(max_steps=max_steps)},
                {"role": "user", "content": f"{_data_summary(df, data_name)}\n\nQuestion: {question}"}]
    use_tools = True
    sandbox = Sandbox(df, time_limit)
    try:
        for step in range(1, max_steps + 1):
            try:
                msg = call(messages, use_tools)
            except Exception as e:
                if use_tools and "tool" in str(e).lower():
                    yield {"type": "info", "text": "Tools not accepted by the API, switching to code-block mode."}
                    use_tools = False
                    messages[0]["content"] += FALLBACK_RULE
                    msg = call(messages, use_tools)
                else:
                    raise

            calls = msg.tool_calls or []
            if calls:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"id": c.id, "type": "function",
                                                 "function": {"name": c.function.name,
                                                              "arguments": c.function.arguments}}
                                                for c in calls]})
                for c in calls:
                    try:
                        code = json.loads(c.function.arguments).get("code", "")
                        result, charts = sandbox.run(code)
                    except json.JSONDecodeError:
                        code, result, charts = c.function.arguments, "ERROR\nArguments were not valid JSON.", []
                    yield {"type": "step", "step": step, "plan": msg.content or "", "code": code,
                           "result": result, "charts": charts}
                    messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
                continue

            code = _extract_code(msg.content)
            if code:
                result, charts = sandbox.run(code)
                yield {"type": "step", "step": step, "plan": msg.content.split("```")[0], "code": code,
                       "result": result, "charts": charts}
                messages.append({"role": "assistant", "content": msg.content})
                messages.append({"role": "user", "content": f"Output:\n{result}"})
                continue

            yield {"type": "report", "text": msg.content or "(empty report)"}
            return

        messages.append({"role": "user",
                         "content": "Step limit reached. Write the final report now, without running code."})
        yield {"type": "report", "text": call(messages, use_tools=False).content or "(empty report)"}
    finally:
        sandbox.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
