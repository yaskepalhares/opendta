# Jupyter kernel

**English** | [Português](jupyter.pt-BR.md)

The optional `nbopendta` kernel runs Stata code in JupyterLab, Jupyter Notebook and VS Code using OpenDTA. You do not need a Stata installation. The kernel supports the same [commands](features.md) as OpenDTA. It does not interpret the percent magics specific to nbstata.

## Install

From the repository root, with a Python 3.11 or newer virtual environment activated, run

```sh
python -m pip install ".[jupyter]"
python -m nbopendta.install --user
jupyter kernelspec list
```

Look for `nbopendta` in the list. Open your notebook interface and select **OpenDTA (nbopendta)**. If you need an interface, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab`.

The registration stores the absolute path to Python. Keep the environment in place and repeat the registration if you move it. To register only in the active environment, use `--sys-prefix` instead of `--user`. To remove the registration, run `jupyter kernelspec uninstall nbopendta`.

## Run the demo

Open [demo.ipynb](../examples/demo.ipynb) and run the cells in order. [demo.do](../examples/demo.do) contains the same commands. The first cell creates five observations and defines a local macro. The second uses the macro to summarize `x`. The third prints the mean (`3`) and fits a regression. The last shows a scatter plot between two lines of text.

Each kernel keeps one OpenDTA session. Data, local macros and results persist across cells. Keep each block of code in one cell. An error stops the cell and leaves earlier changes in place. Restart the kernel for a fresh session.

Only run notebooks you trust. Their code can access files and execute commands as your user.
