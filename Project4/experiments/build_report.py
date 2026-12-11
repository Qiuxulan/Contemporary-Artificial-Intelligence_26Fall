"""Fill the existing LaTeX template without changing its preamble or headings."""
import json
import re
import numpy as np
from pathlib import Path
from audit_template import audit
ROOT=Path(__file__).resolve().parents[1]


def load(name,kind='eval_greedy'):
    return json.loads((ROOT/'results/runs'/name/f'{kind}.json').read_text())


def escape(text):
    table={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(table.get(c,c) for c in str(text))


def fig(name,caption,width='1.0'):
    return '\n'.join([r'\begin{figure}[H]',r'\centering',rf'\includegraphics[width={width}\textwidth]{{figures/{name}.pdf}}',rf'\caption{{{caption}}}',rf'\label{{fig:{name}}}',r'\end{figure}'])


def table(headers,rows,caption,label):
    align='l'+'r'*(len(headers)-1)
    return '\n'.join([r'\begin{table}[H]',r'\centering',rf'\caption{{{caption}}}',rf'\label{{tab:{label}}}',
        rf'\begin{{tabular}}{{{align}}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule',
        *[' & '.join(map(str,row))+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',r'\end{table}'])


def main():
    template=(ROOT/'report/template.original.tex').read_text();preamble=template.split(r'\begin{document}')[0]
    seed=json.loads((ROOT/'results/seed_summary.json').read_text())
    errors=json.loads((ROOT/'results/error_analysis.json').read_text())
    cis=json.loads((ROOT/'results/paired_bootstrap.json').read_text())
    plan=json.loads((ROOT/'experiments/plan.json').read_text())['runs']
    n_epochs=sum(load(p['name'],'finished')['epochs'] for p in plan)
    def metric(name,key='bleu4'):return load(name)['metrics'][key]
    def mean(f,key='bleu4'):return seed[f]['metrics'][key]['mean']
    def ms(f,key='bleu4'):
        r=seed[f]['metrics'][key];d=4 if key=='bertscore_f1' else 2
        return f"{r['mean']:.{d}f}$\\pm${r['sd']:.{d}f}"
    def delta_text(d):return f"提高{d:.2f}" if d>=0 else f"降低{-d:.2f}"
    env=load('gru_base_s42','environment');chosen=json.loads((ROOT/'results/validation_selection.json').read_text())
    identity_path=ROOT/'report/identity.json'
    identity=json.loads(identity_path.read_text()) if identity_path.exists() else {'name':'待填写','student_id':'待填写'}
    body=[r'\begin{document}',r'\begin{center}',r'{\heiti\zihao{2} Seq2Seq模型的设计与实现}',r'\vspace{0.5cm}',
      r'\begin{tabular}{rlrl}',r'课程名称： & 当代人工智能 & 实验名称： & 实验四：Seq2Seq \\',
      f"学生姓名： & {escape(identity['name'])} & 学生学号： & {escape(identity['student_id'])}"+r' \\',r'\end{tabular}',r'\end{center}',r'\vspace{0.3cm}',
      r'\section{实验目的}',
      f'在Multi30k德语到英语翻译任务上，完成RNN与Transformer的设计、训练和统一评估。围绕固定长度编码的局限、注意力的作用以及生成质量的优化开展{len(plan)}次独立训练，累计记录{n_epochs}轮训练。主要比较两种模型在相近参数量下的时间、收敛与性能，并通过对照实验理解结构和训练方法如何影响输出。',
      r'\section{实验环境}',
      f"实验使用8张NVIDIA A800-SXM4-80GB，每卡同时运行一项实验。Python {env['python']}，PyTorch {escape(env['torch'])}，CUDA {escape(env['cuda'])}；训练使用FP32并允许TF32。模型与数据处理、运行命令及完整结果保存在代码和README中，逐次结果见results/results.md。",
      r'\section{实验原理}',r'\subsection{问题定义}',
      r'给定平行语料$\mathcal{D}=\{(x^{(i)},y^{(i)})\}_{i=1}^{N}$，源序列$x=(x_1,\ldots,x_S)$为德语，目标序列$y=(y_1,\ldots,y_T)$为英语。模型按条件概率逐词生成：',
      r'\begin{equation}p_\theta(y\mid x)=\prod_{t=1}^{T}p_\theta(y_t\mid y_{<t},x).\end{equation}',
      r'基础RNN用GRU编码源句，以编码器最终状态初始化解码器；LSTM作为循环单元变体。固定长度状态需要同时保存整句信息，句子变长时容易遗漏细节。加性注意力参考Bahdanau等\cite{bahdanau2015}，为每个解码位置计算源端上下文：',
      r'\begin{equation}e_{t,s}=v^\top\tanh(W_hh_s+W_qq_{t-1}),\quad \alpha_{t,s}=\operatorname{softmax}_s(e_{t,s}),\quad c_t=\sum_s\alpha_{t,s}h_s.\end{equation}',
      r'将$c_t$与目标词嵌入拼接后输入解码器，输出层同时读取解码状态和上下文。乘性变体参考Luong等\cite{luong2015}，改用$q_{t-1}^{\top}Wh_s$评分；双向GRU则拼接前后向状态并映射到解码器维度。',
      r'Transformer通过自注意力与交叉注意力建立序列关系\cite{vaswani2017}：',
      r'\begin{equation}\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.\end{equation}',
      r'多头注意力在不同子空间并行计算，再拼接投影；FFN对各位置执行两层线性变换与ReLU。正弦位置编码提供顺序信息，残差连接与LayerNorm组织各子层。目标端使用因果遮罩，源端使用padding遮罩。Pre-LN将归一化移到子层之前，用于比较优化动态\cite{xiong2020}。',
      r'\subsection{优化目标}',
      r'训练使用teacher forcing，最小化非padding目标token的平均交叉熵；验证另做自由生成，区分“给定正确前缀的预测能力”和“自行续写的能力”。标签平滑组将硬标签替换为$(1-\varepsilon)\mathbf{1}_{y_t}+\varepsilon/V$，取$\varepsilon=0.1$。同一分词下比较损失时使用不含平滑的NLL，困惑度为$\exp(\mathrm{NLL})$。',
      r'\section{实验方法}',r'\subsection{数据处理}',
      r'使用指定的bentrevett/multi30k，保持官方29000/1014/1000条训练、验证、测试划分。统一小写，基础词级模型采用Moses分词，词表仅由训练集词频至少2的词构建，德英词表分别7865和5921；加入PAD、BOS、EOS、UNK，按批动态填充，不过滤或截短样本。',
      r'子词实验参考BPE方法\cite{sennrich2016}，只用训练集德英文本拟合8000项共享字节级词表，两种语言仍使用独立嵌入。测试源端词级未登录词为454/12103，BPE未登录token为0；源端平均长度由12.10增至14.01。子词减少未知词的同时增加解码步数；其NLL按子词计算，与词级NLL分开解读。',
      r'\subsection{模型实现}',
      r'基础GRU为2层、嵌入256维、隐藏状态384维，共9.062M参数；基础Transformer采用3层编码器和3层解码器，宽度256、4头、FFN宽度512、Post-LN，共9.006M参数，相差0.63\%。手写版本自行实现Q/K/V映射、多头拆分、遮罩、FFN、残差及LN，注意力计算使用PyTorch的scaled\_dot\_product\_attention内核。相同权重下与官方版本数值一致，已检查因果性、padding不变性和梯度。',
      r'为区分注意力与参数扩张，增加12.084M无注意力GRU，与12.073M加性注意力GRU对照。其余扩展包括LSTM、乘性注意力、双向编码器、Pre-LN、标签平滑、BPE，以及41.724M的较大Transformer；具体结构差异单独记录。',
      r'共同配置为batch=128、Adam($\beta_1=0.9,\beta_2=0.98,\epsilon=10^{-9}$)、dropout=0.2、梯度裁剪阈值1，初始学习率$8\times10^{-4}$，前2轮线性warm-up后按步数平方根倒数下降，上限40轮。验证BLEU-4连续10轮不提高则早停；保存首次达到验证最大值的权重。基础两模型各比较$4\times10^{-4}$、$8\times10^{-4}$、$1.6\times10^{-3}$，较大模型取$4\times10^{-4}$。五个关键配置使用seed=42/43/44，其余使用42。',
      r'测试统一报告BLEU-1/2/4、ROUGE-L及BERTScore。BLEU采用SacreBLEU默认13a分词与exp平滑；ROUGE-L为默认无词干化句级F1均值；两者乘100。BERTScore按课件使用microsoft/deberta-large-mnli与默认设置，汇总句级F1均值，保持0--1。参考为原始英文句的小写版本，不替换参考中的未知词。',
      r'自由生成从BOS开始，直到EOS或80个token；所有配置先报告贪心。束搜索在验证集比较beam=4、长度归一化$((5+T)/6)^\alpha$中$\alpha=0,0.6,1$，并与贪心一起选择后再测试。训练和验证分别计时，测试生成计时不包含BERTScore。',
      r'\section{实验结果与分析}',r'\subsection{定量结果}',
      r'表\ref{tab:main}为关键配置的三种子均值$\pm$样本标准差，均使用贪心解码。']
    rows=[]
    labels=[('gru_base','GRU'),('tf_base','Transformer'),('gru_additive','GRU+注意力'),('tf_pre_ls','Pre-LN+平滑'),('tf_bpe','Pre-LN+平滑+BPE')]
    for family,label in labels:
        # The full multi-seed table is in results.md; keep this 8-page table readable.
        rows.append([label,f"{mean(family,'bleu1'):.2f}",f"{mean(family,'bleu2'):.2f}",ms(family,'bleu4'),f"{mean(family,'rougeL'):.2f}",ms(family,'bertscore_f1')])
    body.append(table(['模型','BLEU-1','BLEU-2','BLEU-4','ROUGE-L','BERT F1'],rows,'关键模型的统一测试结果（三种子均值；B4与BERT F1另列标准差）','main'))
    tf_gain=mean('tf_base')-mean('gru_base');attn_gain=mean('gru_additive')-mean('gru_base')
    body.append(f"在相近参数量下，Transformer相对基础GRU的BLEU-4{delta_text(tf_gain)}分；加性注意力GRU相对固定上下文GRU{delta_text(attn_gain)}分。两种改动都改变了源句信息到目标位置的传递路径，后续结合长度分层和注意力图检查这种变化体现在哪些输出上。")
    wide=metric('gru_wide_fixed_s42');attn=metric('gru_additive_s42')
    body.append(f"seed42下，参数几乎相同的宽GRU和注意力GRU分别为{wide:.2f}和{attn:.2f} BLEU-4，差{attn-wide:+.2f}。相较于只扩大固定状态，按目标位置重新读取源句的效果可由这一对照直接观察。")
    rows=[]
    ablations=[('lstm_fixed_s42','LSTM'),('gru_wide_fixed_s42','宽GRU'),('gru_general_s42','乘性注意力GRU'),('bigru_additive_s42','双向GRU+注意力'),
      ('gru_additive_ls_s42','注意力GRU+平滑'),('tf_custom_post_s42','手写Post-LN'),('tf_custom_pre_s42','手写Pre-LN'),
      ('tf_pre_ls_s42','Pre-LN+平滑'),('tf_bpe_s42','再加BPE'),('tf_large_bpe_s42','较大BPE Transformer')]
    for name,label in ablations:
        c=load(name,'config');f=load(name,'finished');m=load(name)['metrics']
        rows.append([label,f"{c['parameters']/1e6:.2f}",f"{f['best_epoch']}/{f['epochs']}",f"{f['best_val_bleu4']:.2f}",f"{m['bleu4']:.2f}",f"{m['bertscore_f1']:.4f}"])
    body.append(table(['配置','参数M','最佳/实际轮','验证B4','测试B4','BERT F1'],rows,'结构与生成优化对照（seed42，贪心）','ablation'))
    pre=metric('tf_custom_pre_s42');post=metric('tf_custom_post_s42');ls=metric('tf_pre_ls_s42')
    body.append(f"手写Transformer从Post-LN改为Pre-LN，BLEU-4变化{pre-post:+.2f}；在同一Pre-LN结构上加入标签平滑，变化{ls-pre:+.2f}。Pre-LN的裁剪前梯度范数低于Post-LN，但测试BLEU没有同步提高；优化动态变平稳与最终生成质量改善，并不是同一件事。")
    bpe=mean('tf_bpe')-mean('tf_pre_ls');large=metric('tf_large_bpe_s42')
    body.append(f"BPE组的三种子平均BLEU-4相对词级Pre-LN+平滑组{delta_text(bpe)}分。较大BPE模型为{large:.2f}，相对同种子小BPE模型变化{large-metric('tf_bpe_s42'):+.2f}；其参数量从10.107M增至41.724M。容量、序列长度和正则化共同决定小数据上的表现，参数增加的价值需要同时看训练耗时和泛化结果。")
    lb=load('tf_large_bpe_s42','eval_beam_selected')['metrics'];sb=load('tf_bpe_s42','eval_beam_selected')['metrics']
    body.append(f"参数扩张约4.13倍后，同种子束搜索BLEU-4仅由{sb['bleu4']:.2f}变为{lb['bleu4']:.2f}，BERTScore F1由{sb['bertscore_f1']:.4f}变为{lb['bertscore_f1']:.4f}。本次较大模型的测试收益有限，小BPE模型已取得接近的质量。")
    for family,g in chosen.items():
        base='gru_base_s42' if family=='gru' else 'tf_base_s42'
        win=g['chosen'];val=load(win,'finished')['best_val_bleu4'];test=metric(win)
        body.append(f"{('GRU' if family=='gru' else 'Transformer')}学习率对照由验证集选中{load(win,'config')['lr']:.4g}，最佳验证BLEU-4为{val:.2f}，测试为{test:.2f}。完整候选曲线和原始配置均保留。")
    body += [r'\subsection{可视化分析}',
      fig('training_dynamics','五个关键配置的训练NLL、验证NLL、验证BLEU、质量随训练时间的变化、裁剪前梯度范数与训练吞吐。均值曲线取共有轮次，阴影为样本标准差；时间曲线逐次展示。NLL与吞吐按各自token粒度计量。'),
      fig('performance','词面指标与BERTScore的三种子统计、训练成本与质量，以及循环模型的注意力和容量对照。所有指标来自冻结的验证最优权重。')]
    gru_time=np.mean([load(f'gru_base_s{s}','finished')['train_seconds'] for s in [42,43,44]])
    tf_time=np.mean([load(f'tf_base_s{s}','finished')['train_seconds'] for s in [42,43,44]])
    body.append(f"基础GRU与Transformer平均训练时间分别为{gru_time/60:.2f}和{tf_time/60:.2f}分钟，总耗时同时受单轮速度与实际轮数影响。Transformer在训练中并行计算目标位置，RNN仍需沿时间递推；两者在自由生成时都必须逐步输出，因此训练吞吐和生成速度应分开观察。")
    attn_time=np.mean([load(f'gru_additive_s{s}','finished')['train_seconds'] for s in [42,43,44]])
    body.append(f"本实现的基础GRU单轮更快，teacher forcing下可用cuDNN整段处理；加入注意力后逐步计算上下文，平均训练时间增至{attn_time/60:.2f}分钟。注意力带来质量收益，也付出了明显的训练成本。")
    body.append(fig('design_decoding','Transformer结构消融与解码对照。热力图为验证BLEU-4增益；柱图为验证选定解码在测试集上的BLEU-4增益。'))
    gb=load('gru_additive_s42','eval_beam_selected')['metrics']['bleu4']-metric('gru_additive_s42')
    tb=load('tf_base_s42','eval_beam_selected')['metrics']['bleu4']-metric('tf_base_s42')
    body.append(f"验证选定的束搜索在测试上使注意力GRU提高{gb:.2f} BLEU分，基础Transformer提高{tb:.2f}分。seed42的基础GRU选择alpha=0，BPE模型选择alpha=1，说明模型与分词改变后，合适的长度偏置也会变化。")
    body.append(fig('error_patterns','按相同源句长度和词级未登录词数分层的测试BLEU、生成/参考长度比分布，以及固定上下文与注意力GRU的逐句BERTScore对应关系。括号标注子集样本数。'))
    bins=errors['bin_results'];short='length_1_10';long='length_21_plus'
    for name,label in [('gru_base_s42','基础GRU'),('gru_additive_s42','注意力GRU'),('tf_base_s42','基础Transformer')]:
        body.append(f"{label}在源句不超过10词与至少21词的子集上，BLEU-4分别为{bins[name][short]['bleu4']:.2f}和{bins[name][long]['bleu4']:.2f}。")
    bw=bins['tf_bpe_s42'];ww=bins['tf_pre_ls_s42'];one='src_oov_1';many='src_oov_2_plus'
    body.append(f"最长子集有{bw[long]['n']}条句子，三类模型都出现性能下降。源端恰有1个未登录词的{bw[one]['n']}条样本上，BPE与词级Pre-LN+平滑的BLEU-4分别为{bw[one]['bleu4']:.2f}和{ww[one]['bleu4']:.2f}；至少2个未登录词的{bw[many]['n']}条样本上，两者为{bw[many]['bleu4']:.2f}和{ww[many]['bleu4']:.2f}，BERTScore F1却由{ww[many]['bertscore_f1']:.4f}增至{bw[many]['bertscore_f1']:.4f}。子词对语义匹配的改善与完整词组的复现程度并不总是同步。")
    body.append(fig('attention_maps','固定测试样本42和137的自由生成注意力：加性GRU与手写Transformer最后一层的两个交叉注意力头。纵轴为实际生成词，横轴为源词，颜色范围统一为0--1。'))
    final=json.loads((ROOT/'results/final_validation_selection.json').read_text())
    winner=final['selected'];fm=final['test_metrics'];cfg=load(winner['name'],'config')
    body.append(f"固定seed42按验证BLEU-4选择最终系统，得到{escape(winner['name'])}，使用{('验证选定的束搜索' if winner['mode']=='beam_selected' else '贪心解码')}，验证BLEU-4为{winner['validation_bleu4']:.2f}。其测试BLEU-1/2/4为{fm['bleu1']:.2f}/{fm['bleu2']:.2f}/{fm['bleu4']:.2f}，ROUGE-L为{fm['rougeL']:.2f}，BERTScore F1为{fm['bertscore_f1']:.4f}。")
    body += [r'\section{讨论}',
      r'注意力图呈现模型在生成不同目标词时如何分配源端权重，可以辅助检查重复、遗漏与词序调整。不同头的分工也不必完全相同；我把它与生成文本和分层指标一起观察，以区分局部对齐与整句表达质量。']
    ex=next(x for x in errors['examples'] if x['index']==137)
    body.append('样本42的源句为Leute sitzen in einem Zug，各模型都保留了people、sit和train等主要信息，差异集中在动词形式和介词。样本137则包含Bier-Zapfhähne与Weihnachtsdekoration，词级词表把两处内容映射为UNK。注意力GRU找到了bar和ceiling，但出现a couple of a couple的重复；词级Transformer保留了UNK，并把Decke译成blanket。图中该词的注意力仍集中在decke，说明位置对齐清晰时，语境中的词义选择仍可能出错。')
    body.append('BPE输出中恢复了beer和decorations，但生成了taphies这样的不自然词形，并引入are putting动作，仍把ceiling译为blanket。我因此把“消除UNK”与“表达正确”分开看：子词让模型有机会组合未见词，能否正确组合词形、保留实体与位置关系，还需要结合整句输出判断。完整参考句与各模型预测保存在结果记录中。')
    pair=cis['gru_base_s42__gru_additive_s42']['ci95']['bleu4']
    body.append(f"固定seed42权重，对1000条测试句做2000次配对重采样，注意力GRU相对基础GRU的BLEU-4差值95\\%区间为[{pair[0]:.2f}, {pair[1]:.2f}]。三种子统计观察训练随机性，句级重采样观察测试样本组成的影响，两者共同补充单次分数。")
    body.append('我在这次实验中更关注“模型从哪里获得信息、在哪一步出现误差”。较低的teacher-forced NLL表示正确前缀下的预测改善，自由生成还会累积前面步骤的错误；同样，BLEU强调连续词组匹配，ROUGE-L关注序列重叠，BERTScore比较上下文语义。因此，指标之间的差异本身也能提示哪些表达得到了改善。')
    body += [r'\section{实验总结}',
      '本实验完成了数据预处理、RNN与Transformer构建、训练记录、统一测试和可视化，并围绕注意力、归一化位置、标签平滑、子词和束搜索开展对照。我学会了将参数量、训练时间和性能放在一起比较，也通过输出示例与分层统计追踪误差来源。后续可以在相同数据和预算下进一步研究更长序列的覆盖情况与解码效率。',
      r'\begin{thebibliography}{9}',
      r'\bibitem{bahdanau2015} Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.',
      r'\bibitem{luong2015} Luong T, Pham H, Manning C D. Effective Approaches to Attention-based Neural Machine Translation. EMNLP, 2015.',
      r'\bibitem{vaswani2017} Vaswani A, et al. Attention Is All You Need. NeurIPS, 2017.',
      r'\bibitem{sennrich2016} Sennrich R, Haddow B, Birch A. Neural Machine Translation of Rare Words with Subword Units. ACL, 2016.',
      r'\bibitem{xiong2020} Xiong R, et al. On Layer Normalization in the Transformer Architecture. ICML, 2020.',
      r'\end{thebibliography}',r'\end{document}']
    # Keep every paragraph and panel, placing analysis beside the figure it explains.
    def take(prefix):
        index=next(i for i,x in enumerate(body) if x.startswith(prefix))
        return body.pop(index)
    timing=take('基础GRU与Transformer平均训练时间')
    implementation=take('本实现的基础GRU单轮更快')
    interpretation=take('我在这次实验中更关注')
    interval=take('固定seed42权重，对1000条测试句')
    final_system=take('固定seed42按验证BLEU-4选择最终系统')
    decoding=take('验证选定的束搜索在测试上')
    index=next(i for i,x in enumerate(body) if 'figures/training_dynamics.pdf' in x)
    body[index+1:index+1]=[timing,implementation,interpretation]
    index=next(i for i,x in enumerate(body) if 'figures/performance.pdf' in x)
    body[index+1:index+1]=[interval,final_system]
    index=next(i for i,x in enumerate(body) if 'figures/error_patterns.pdf' in x)
    body[index+1:index+1]=[decoding]
    # Ordinary prose follows the template's existing 2em indent and zero parskip.
    started=False
    for i,chunk in enumerate(body):
        if chunk.startswith(r'\section{'):started=True
        if started and chunk and not chunk.startswith(chr(92)):
            body[i]=chunk+'\n'
    dest=ROOT/'report/report.tex';dest.write_text(preamble+'\n'.join(body)+'\n')
    result=audit(dest);(ROOT/'results/template_audit.json').write_text(json.dumps(result,indent=2))
    print('Wrote report/report.tex; template invariants:',result)

if __name__=='__main__':main()
