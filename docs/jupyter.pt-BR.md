# Kernel do Jupyter

[English](jupyter.md) | **Português**

Com o kernel opcional `nbopendta`, você pode executar código Stata no JupyterLab, no Jupyter Notebook e no VS Code usando o OpenDTA. Não é preciso instalar o Stata. O kernel aceita os mesmos [comandos](features.pt-BR.md) que o OpenDTA. Ele não interpreta os comandos mágicos com sinal de porcentagem específicos do nbstata.

## Instalar

Na raiz do repositório, com um ambiente virtual do Python 3.11 ou mais recente ativado, execute

```sh
python -m pip install ".[jupyter]"
python -m nbopendta.install --user
jupyter kernelspec list
```

Confira se `nbopendta` aparece na lista. Abra a interface de notebooks e selecione **OpenDTA (nbopendta)**. Se precisar de uma interface, instale o JupyterLab com `python -m pip install jupyterlab` e execute `jupyter lab`.

O registro guarda o caminho absoluto do Python. Mantenha o ambiente no mesmo lugar e repita o registro se mudar a pasta de lugar. Para registrar o kernel só no ambiente ativo, use `--sys-prefix` no lugar de `--user`. Para remover o registro, execute `jupyter kernelspec uninstall nbopendta`.

## Executar o exemplo

Abra [demo.ipynb](../examples/demo.ipynb) e execute as células na ordem em que aparecem. O arquivo [demo.do](../examples/demo.do) contém os mesmos comandos. A primeira célula cria cinco observações e define uma macro local. A segunda usa a macro para calcular as estatísticas descritivas de `x`. A terceira mostra a média (`3`) e ajusta uma regressão. A última mostra um gráfico de dispersão entre duas linhas de texto.

Cada kernel mantém uma sessão do OpenDTA. Os dados, as macros locais e os resultados ficam disponíveis nas células seguintes. Mantenha cada bloco de código em uma única célula. Um erro interrompe a execução da célula e preserva as alterações anteriores. Reinicie o kernel para começar uma nova sessão.

Execute apenas notebooks de fontes confiáveis. O código pode acessar arquivos e executar comandos com as permissões do seu usuário.
