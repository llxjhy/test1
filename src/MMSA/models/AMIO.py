"""
AMIO -- All Model in One
这是一个 "代理模型选择器"，它根据参数自动实例化指定的多模态模型，并提供统一的前向接口 forward()。
其核心作用是将多个模型（如 TFN、LMF、MISA、MulT 等）统一封装在一个类中，便于在运行时根据配置选择不同模型进行训练或测试。
"""
import torch.nn as nn

from .multiTask import *
from .singleTask import *
from .missingTask import *
from .subNets import AlignSubNet
from pytorch_transformers import BertConfig

class AMIO(nn.Module):
    def __init__(self, args):
        super(AMIO, self).__init__()
        self.MODEL_MAP = {
            # single-task
            'tfn': TFN,
            'lmf': LMF,
            'mfn': MFN,
            'ef_lstm': EF_LSTM,
            'lf_dnn': LF_DNN,
            'graph_mfn': Graph_MFN,
            'mctn': MCTN,
            'bert_mag': BERT_MAG,
            'mult': MULT,
            'misa': MISA,
            'mfm': MFM,
            'mmim': MMIM,
            'cenet': CENET,
            'almt': ALMT,
            # multi-task
            'mtfn': MTFN,
            'mlmf': MLMF,
            'mlf_dnn': MLF_DNN,
            'self_mm': SELF_MM,
            'tetfn': TETFN,
            # missing-task
            'tfr_net': TFR_NET
        }

        """
        有些模型要求输入模态具有相同长度（例如 MulT, TFN 等）；
        这段代码会初始化一个 AlignSubNet 网络，通过平均池化（avg_pool）将 text, audio, vision 的序列对齐；
        同时自动更新 args['seq_lens']。
        """
        self.need_model_aligned = args.get('need_model_aligned', None)
        # simulating word-align network (for seq_len_T == seq_len_A == seq_len_V)
        if(self.need_model_aligned):
            self.alignNet = AlignSubNet(args, 'avg_pool')
            if 'seq_lens' in args.keys():
                args['seq_lens'] = self.alignNet.get_seq_len()

        #通过map和args参数得到具体的选择的模型
        lastModel = self.MODEL_MAP[args['model_name']]

        if args.model_name == 'cenet':#如果是CENet这个模型
            config = BertConfig.from_pretrained(args.pretrained, num_labels=1, finetuning_task='sst')
            self.Model = CENET.from_pretrained(args.pretrained, config=config, pos_tag_embedding=True, senti_embedding=True, polarity_embedding=True, args=args)
        else:#别的模型
            self.Model = lastModel(args)

    #向传播接口 forward
    def forward(self, text_x, audio_x, video_x, *args, **kwargs):
        if(self.need_model_aligned):
            text_x, audio_x, video_x = self.alignNet(text_x, audio_x, video_x)
        return self.Model(text_x, audio_x, video_x, *args, **kwargs)
