Instruções de instalação e execução do projeto. Sobre o código original, alterações pontuais foram realizadas, como download automático do dataset CIFAR-100, utilização de CUDA e adaptações para permitir a realização de ablações.

## Instalação

Em `classfication_release/`, crie o ambiente, instalar o PyTorch compatível com a CUDA da máquina e as dependências:

```bash
cd classfication_release
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Instalar PyTorch com CUDA pelo seletor oficial: https://pytorch.org/get-started/locally/
bash install.sh
python -c 'import torch; print(torch.cuda.is_available())' #precisa imprimir True
```
## CIFAR-100

 Executar as sete variantes:

```bash
bash run_all_experiments.sh
```

Defaults: seed 42, 30 épocas, batch 64, entrada 128x128, LR `4e-3`, warmup 5 épocas e 4 workers. As saídas ficam em `outputs/`.

## ImageNet-100

Baixar (ImageNet-1K)[https://www.kaggle.com/api/v1/datasets/download/ambityga/imagenet100] e organizar a origem como `train/<classe>/` e `val/<classe>/`. Preparar as 100 classes usadas pelo projeto:
    
```bash
python prepare_imagenet100.py \
  --src /caminho/para/ILSVRC/Data/CLS-LOC \
  --dst ./data/imagenet100_imagefolder \
  --n-classes 100 --max-train-per-class 0 --resize 160 --workers 8 --seed 0
```

Para repetir as variantes ImageNet utilizadas no relatório (`01`, `02`, `04`):

```bash
DATA_PATH=./data/imagenet100_imagefolder \
VARIANTS="01 02 04" SEEDS="42" TAG=imnet100_reprod \
bash run_all_experiments_imnet100.sh
```

O runner usa 30 épocas, batch 64, entrada 128x128, LR `4e-3`, warmup 5 e 4 workers. Saídas: `outputs/imnet100_reprod/`.

## Gráficos

```bash
python plot_accuracies.py --root outputs/imnet100_reprod
```

Gera gráficos de Top-1/Top-5 por época, duração e pico de VRAM na pasta analisada.

## Scripts diversos
Alguns scripts auxiliares estão disponíveis na pasta `/scripts/`.