# A correlac¸ ˜ao cruzada entre canais na classificação de ECGs

## Apresentação

Esse projeto surgiu no contexto da disciplina de pós-graduação _IA753A - Análise de Sinais Biológicos_, oferecida no primeiro semestre de 2026 (2026.1), na Unicamp, sob a supervisão dos professores Leonardo Abdala Elias e Ricardo Gonçalves Molinari, do Departamento de Eletrônica e Engenharia Biomédica (DEEB) da Faculdade de Engenharia Elétrica e de Computação (FEEC).

|Name | RA | Especialização |
|--|--|--|
| Daniel Neto | 169408 | Engenharia da Computação |
| João Pagnan | 199727 | Engenharia da Computação|

## Resumo

A classificação de ritmos de Eletrocardiograma (ECG) é crítica para a detecção de doenças cardio-vasculares, porém o treinamento de redes profundas requere usualmente um grande número de dados rotulados por especialistas. O Aprendizado Auto-Supervisionado (SSL) oferece uma alternativa promissora ao aproveitar dados não rotulados para aprender representações latentes robustas. Este estudo adapta a arquitetura *Temporal Self-Supervised Learning* (TSSL), utilizando a correlação cruzada entre canais como parte de uma função de *loss* para capturar dinâmicas cardíacas espaço-temporais. 
O modelo foi comparado com sua versão supervisionada, em regimes distintos de acesso a dados rotulados. Enquanto o TSSL atingiu resultados competitivos em cenários de abundância de dados rotulados (acurácia balanceada de 92,15% para 4 classes), sua real vantagem veio à tona nos cenários com poucos dados rotulados. Crucialmente, quando treinado durante a tarefa de pretexto com somente 10% dos dados, o modelo auto-supervisionado superou significativamente sua contra-parte supervisionada nas métricas de AUROC, acurácia balanceada e \recall (em +15 p.p., +15 p.p. e +23 p.p., respectivamente). Também foram feitas ablações com a função de *loss* de canais introduzida para todos os cenários. A integração da correlação cruzada entre canais com o modelo o guiou para o aprendizado de representações latentes de maior qualidade, especialmente no cenário com escassez de dados rotulados (+8 p.p. na acurácia balanceada).