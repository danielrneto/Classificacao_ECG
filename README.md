# A correlação cruzada entre canais na classificação de ECGs

## Apresentação

Esse projeto surgiu no contexto da disciplina de pós-graduação _IA753A - Análise de Sinais Biológicos_, oferecida no primeiro semestre de 2026 (2026.1), na Unicamp, sob a supervisão dos professores Leonardo Abdala Elias e Ricardo Gonçalves Molinari, do Departamento de Eletrônica e Engenharia Biomédica (DEEB) da Faculdade de Engenharia Elétrica e de Computação (FEEC).

|Name | RA | Especialização |
|--|--|--|
| Daniel Neto | 169408 | Engenharia da Computação |
| João Pagnan | 199727 | Engenharia da Computação|

## Abstract

The classification of Electrocardiogram (ECG) rhythms is critical for the detection of cardiovascular diseases, but training deep networks usually requires a large amount of data labeled by specialists. Self-Supervised Learning (SSL) offers a promising alternative by leveraging unlabeled data to learn robust latent representations. This study adapts the Temporal Self-Supervised Learning (TSSL) architecture, utilizing the Pearson correlation between channels as part of the channel loss function to capture spatio-temporal cardiac dynamics.
The model was compared to its supervised version across distinct regimes of access to labeled data. While TSSL achieved competitive results in scenarios with an abundance of labeled data (balanced accuracy of 87.85% for four classes), its true advantage became clear in scenarios with limited labeled data. Crucially, when trained during the downstream task with only 10% of the data, the self-supervised model significantly outperformed its supervised counterpart in AUROC, balanced accuracy, and Cohen's kappa metrics (by +13 p.p., +22 p.p., and +28 p.p., respectively). Ablation studies were also performed with the introduced channel loss function across all scenarios. The integration of Pearson correlation between channels into the model guided it toward learning higher-quality latent representations, especially in the data-scarce scenario (+12 p.p. in balanced accuracy). Finally, the proposed change in the channel loss function in this project improves TSSL's performance relative to its original version.

## Resumo

A classificação de ritmos de Eletrocardiograma (ECG) é crítica para a detecção de doenças cardio-vasculares, porém o treinamento de redes profundas requere usualmente um grande número de dados rotulados por especialistas. O Aprendizado Auto-Supervisionado (SSL) oferece uma alternativa promissora ao aproveitar dados não rotulados para aprender representações latentes robustas. Este estudo adapta a arquitetura *Temporal Self-Supervised Learning* (TSSL), utilizando a correlação de Pearson entre canais como parte da função de *loss* de canais para capturar dinâmicas cardíacas espaço-temporais. 
O modelo foi comparado com sua versão supervisionada, em regimes distintos de acesso a dados rotulados. Enquanto o TSSL atingiu resultados competitivos em cenários de abundância de dados rotulados (acurácia balanceada de 87,85% para quatro classes), sua real vantagem veio à tona nos cenários com poucos dados rotulados. Crucialmente, quando treinado durante a tarefa de *downstream* com somente 10% dos dados, o modelo auto-supervisionado superou significativamente sua contra-parte supervisionada nas métricas de AUROC, acurácia balanceada e kappa de Cohen (em +13 p.p., +22 p.p. e +28 p.p., respectivamente). Também foram feitas ablações com a função de *loss* de canais introduzida para todos os cenários. A integração da correlação de Pearson entre canais com o modelo o guiou para o aprendizado de representações latentes de maior qualidade, especialmente no cenário com escassez de dados rotulados (+12 p.p. na acurácia balanceada). Por fim, a mudança na *loss* de canais proposta neste projeto melhora o desempenho do TSSL em relação à sua versão original.
