import os
import re
import torch
from torch import nn
from torch.nn.init import xavier_uniform_
from torch.nn.init import constant_
import math
import torch.nn.functional as F
from enum import IntEnum
import numpy as np
from pykt.utils.cl import same_class_contrast_loss,info_nce

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Dim(IntEnum):
    batch = 0
    seq = 1
    feature = 2

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(-1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + self.variance_epsilon)
        return self.weight * x + self.bias
class LTKT(nn.Module):
    def __init__(self, n_question, n_pid, d_model, n_blocks, dropout, d_ff=256, 
            kq_same=1, final_fc_dim=512, num_attn_heads=8, separate_qa=False, l2=1e-5,des='', emb_type="qid", emb_path="", pretrain_dim=768):
        super().__init__()
        """
        Input:
            d_model: dimension of attention block
            final_fc_dim: dimension of final fully connected net before prediction
            num_attn_heads: number of heads in multi-headed attention
            d_ff : dimension for fully conntected net inside the basic block
            kq_same: if key query same, kq_same=1, else = 0
        """
        self.model_name = "ltkt"
        self.n_question = n_question
        self.dropout = dropout
        self.kq_same = kq_same
        self.n_pid = n_pid
        self.l2 = l2
        self.model_type = self.model_name
        self.separate_qa = separate_qa
        self.emb_type = emb_type
        self.des=des
        embed_l = d_model
        if self.n_pid > 0:
            self.difficult_param = nn.Embedding(self.n_pid+1, 1) # 题目难度
            self.q_embed_diff = nn.Embedding(self.n_question+1, embed_l) # question emb, 总结了包含当前question（concept）的problems（questions）的变化
            self.qa_embed_diff = nn.Embedding(2 * self.n_question + 1, embed_l) # interaction emb, 同上
        
        if emb_type.startswith("qid"):
            # n_question+1 ,d_model
            self.q_embed = nn.Embedding(self.n_question, embed_l)
            if self.separate_qa: 
                self.qa_embed = nn.Embedding(2*self.n_question+1, embed_l) # interaction emb
            else: # false default
                self.qa_embed = nn.Embedding(2, embed_l)

        # Architecture Object. It contains stack of attention block
        self.model = Architecture(n_question=n_question, n_blocks=n_blocks, n_heads=num_attn_heads, dropout=dropout,
                                    d_model=d_model, d_feature=d_model / num_attn_heads, d_ff=d_ff,  kq_same=self.kq_same, model_type=self.model_type, emb_type=self.emb_type)

        self.out = nn.Sequential(
            nn.Linear(d_model + embed_l,
                      final_fc_dim), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim, 256), nn.ReLU(
            ), nn.Dropout(self.dropout),
            nn.Linear(256, 1)
        )
        self.reset()

    def reset(self):
        for p in self.parameters():
            if p.size(0) == self.n_pid+1 and self.n_pid > 0:
                torch.nn.init.constant_(p, 0.)

    def base_emb(self, q_data, target):
        q_embed_data = self.q_embed(q_data)  # BS, seqlen,  d_model# c_ct
        if self.separate_qa:
            qa_data = q_data + self.n_question * target
            qa_embed_data = self.qa_embed(qa_data)
        else:
            # BS, seqlen, d_model # c_ct+ g_rt =e_(ct,rt)
            qa_embed_data = self.qa_embed(target)+q_embed_data
        return q_embed_data, qa_embed_data

    def forward(self, q_data, target, pid_data=None, qtest=False):
        emb_type = self.emb_type


        # Batch First
        if emb_type.startswith("qid"):
            q_embed_data, qa_embed_data = self.base_emb(q_data, target)
        q_embed_data_=q_embed_data
        pid_embed_data = None
        if self.n_pid > 0: # have problem id
            q_embed_diff_data = self.q_embed_diff(q_data)  # d_ct 总结了包含当前question（concept）的problems（questions）的变化
            pid_embed_data = self.difficult_param(pid_data)  # uq 当前problem的难度
            q_embed_data = q_embed_data + pid_embed_data * \
                q_embed_diff_data  # uq *d_ct + c_ct # question encoder

            qa_embed_diff_data = self.qa_embed_diff(
                target)  # f_(ct,rt) or #h_rt (qt, rt)差异向量
            if self.separate_qa:
                qa_embed_data = qa_embed_data + pid_embed_data * \
                    qa_embed_diff_data  # uq* f_(ct,rt) + e_(ct,rt)
            else:
                qa_embed_data = qa_embed_data + pid_embed_data * \
                    (qa_embed_diff_data+q_embed_diff_data)  # + uq *(h_rt+d_ct) # （q-response emb diff + question emb diff）
            c_reg_loss = (pid_embed_data ** 2.).sum() * self.l2 # rasch部分loss
        else:
            c_reg_loss = 0.

        # res=save_tensor_limited("/home/q23301274/qjq/pykt/draw2/",torch.concat([q_embed_data,q_data.unsqueeze(-1)],-1),10)
        # if res==False:
        #     aaa=1
        # BS.seqlen,d_model
        # Pass to the decoder
        # output shape BS,seqlen,d_model or d_model//2
        d_output,pl = self.model(q_embed_data, qa_embed_data, pid_embed_data,q_data,q_embed_data_)

        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        output = self.out(concat_q).squeeze(-1)
        m = nn.Sigmoid()
        preds = m(output)
        c_reg_loss=pl*0.1+c_reg_loss
        if not qtest:
            return preds, c_reg_loss
        else:
            return preds, c_reg_loss, concat_q


class Architecture(nn.Module):
    def __init__(self, n_question,  n_blocks, d_model, d_feature,
                 d_ff, n_heads, dropout, kq_same, model_type, emb_type):
        super().__init__()
        """
            n_block : number of stacked blocks in the attention
            d_model : dimension of attention input/output
            d_feature : dimension of input in each of the multi-head attention part.
            n_head : number of heads. n_heads*d_feature = d_model
        """
        self.d_model = d_model
        self.model_type = model_type

        if model_type in {'ltkt'}:
            self.blocks_1 = nn.ModuleList([
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same, emb_type=emb_type,apply_posemb=6)
                for _ in range(n_blocks)
            ])
            self.blocks_2 = nn.ModuleList([
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same, emb_type=emb_type,apply_posemb=6)
                for _ in range(n_blocks*2)
            ])
        
        self.block5=TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same,apply_posemb=6, emb_type=emb_type)
        self.block5_1=TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same,apply_posemb=6, emb_type=emb_type)
        #self.block7=TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
        #                         d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same,apply_posemb=6, emb_type=emb_type)
        self.block6=TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same,apply_posemb=8, emb_type=emb_type)
        self.con=nn.Sequential(
            nn.Linear(d_model,
                      d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        self.token1=nn.Parameter(torch.randn(1, 1, d_model))
        self.token2=nn.Parameter(torch.randn(1, 1, d_model))
        #self.token3=nn.Parameter(torch.randn(1, 1, d_model))
        self.proj=nn.Sequential(
            nn.Linear(d_model*1,
                      d_model)
        )
        self.proj1=nn.Sequential(
            nn.Linear(d_model*1,
                      d_model)
        )
        self.block_patcher=nn.Sequential(
            nn.Linear(d_model*2 ,
                      d_model), nn.Tanh(),
            nn.Linear(d_model, 2),
        )
        #self.conv1d=CausalConv1d(d_model,d_model,6)
        #self.gate=nn
        #self.linear_conv=nn.Linear(self.p_k,d_model)
    def forward(self, q_embed_data, qa_embed_data, pid_embed_data,q_data,q_embed):
        # target shape  bs, seqlen
        #print(q_embed_data.shape)
        seqlen, batch_size = q_embed_data.size(1), q_embed_data.size(0)

        qa_pos_embed = qa_embed_data
        q_pos_embed = q_embed_data

        y = qa_pos_embed
        seqlen, batch_size = y.size(1), y.size(0)
        x = q_pos_embed
        #x_low,x_high,x=self.filter_layer(x)
        #y_low,y_high,y=self.filter_layer(y)
        
        with torch.no_grad():
            #other_mask=self.gene_patch_inside_mask(q_data)
            other_mask_=self.gene_patch_inside_mask(q_data,False)
            #patch_concept_mask,patch_mask_=self.gene_patch_mask(q_data)
            #other_mask_,mask_cl=self.gene_patch_time(20,seqlen,batch_size,q_data)
        
        patch_mask=self.gene_patch_mask2(q_embed_data,q_embed)
        #patch_mask=other_mask_.squeeze(1).float()
        #find which patch will be compute,we set the last one q
        selected_mask=patch_mask.sum(-1)>0 #取最少为4的
        mask_sim=(other_mask_.squeeze(1).sum(-1)>0)&(q_data>0)
        mask_cl=self.select_list(q_data) #不包括当前的信息
        mask_cl_selected=(mask_cl*selected_mask.unsqueeze(-2).float())==1
        #只取15个最近的
        mask_cl_selected_mask=torch.sum(mask_cl_selected,-1,keepdim=True)-torch.cumsum(mask_cl_selected,-1)
        mask_cl_selected=mask_cl_selected&(mask_cl_selected_mask<15)

        ''''''
        #patch_mask[:,:,0]=True
        #mask_cl_selected[:,:,0]=True
        #pl=self.patch_loss(patch_mask,patch_fit_mask,q_embed_data,q_data,patch_select_mask[:,-1,:],ps_mask.squeeze(1))
        patch_rep_concept=self.block5(1,y,y,y,other_mask=patch_mask.unsqueeze(1))
        patch_rep_concept_=self.block5_1(1,x,x,x,other_mask=patch_mask.unsqueeze(1))
        #patch_rep_concept=self.block5_0(1,self.token.repeat(batch_size,seqlen,1),patch_rep_concept,patch_rep_concept,other_mask=patch_mask.unsqueeze(1))
        #patch_rep_concept=self.block5_1(1,patch_rep_concept,patch_rep_concept,patch_rep_concept,other_mask=patch_mask.unsqueeze(1))
        #patch_rep_concept=self.block5_1(1,patch_rep_concept,patch_rep_concept,patch_rep_concept,other_mask=patch_mask.unsqueeze(1))
        per_rep=patch_rep_concept+patch_rep_concept_
        per_rep_=self.con(patch_rep_concept)
        #per_rep=torch.concat((self.token3.repeat(batch_size,1,1),per_rep),dim=1)
        #mask_cl_selected=torch.concat((torch.ones(batch_size,mask_cl_selected.shape[1],1).to(device)==1,mask_cl_selected),dim=2)
        #mask_cl_selected=torch.concat((torch.ones(batch_size,1,mask_cl_selected.shape[2]).to(device)==1,mask_cl_selected),dim=1).contiguous()
        #gate= torch.sigmoid(self.con(per_rep))*per_rep
        cl_loss=self.cl_loss2(per_rep_,mask_cl_selected[:,-1,:],q_data)
        #cl_loss=0. # for eval
        #x_p = self.block7(mask=1, query=x, key=x,values=x, apply_pos=False, pdiff=pid_embed_data)

        patch_rep=((per_rep_.unsqueeze(1))*(mask_cl_selected.float().unsqueeze(-1))).sum(-2)/mask_cl_selected.sum(-1).clamp_min(1).unsqueeze(-1)
        patch_rep=self.block6(1,self.token1.repeat(batch_size,seqlen,1),self.token2.repeat(batch_size,seqlen,1),per_rep+patch_rep,other_mask=mask_cl_selected.unsqueeze(1))
        #patch_rep=self.block6(1,x,per_rep+patch_rep,per_rep+patch_rep,other_mask=mask_cl_selected.unsqueeze(1))
        #patch_rep=self.conv1d(per_rep+patch_rep)
        #patch_rep=patch_rep[:,1:]
        #pl=self.patch_loss(patch_mask,patch_fit_mask,q_embed_data,q_data,patch_select_mask[:,-1,:],ps_mask.squeeze(1))
        #patch_rep
        # high 
        #rec_patch=self.con(torch.concat((patch_os,patch_rep),dim=-1))

        #other_mask =(torch.tril(torch.ones((1, 1, seqlen, seqlen)),0) == 1).to(device)*(~other_mask_)
        #patch_rep=self.block6(1,self.token1.repeat(batch_size,seqlen,1),self.token2.repeat(batch_size,seqlen,1),x,other_mask=mask_cl_selected.unsqueeze(1))
        #high_pass = x - patch_rep  # [batch, seq_len, hidden]
        x = x + self.proj(patch_rep)
        y = y + self.proj1(patch_rep)

        #hidden_states = self.out_dropout(sequence_emb_fft)
        #x = self.LayerNorm(hidden_states + x)

        # encoder
        for block in self.blocks_1:  # encode qas, 对0～t-1时刻前的qa信息进行编码
            y = block(mask=1, query=y, key=y, values=y, pdiff=pid_embed_data) # yt^
        flag_first = True
        for block in self.blocks_2:
            if flag_first:  # peek current question
                x = block(mask=1, query=x, key=x,
                          values=x, apply_pos=False, pdiff=pid_embed_data) # False: 没有FFN, 第一层只有self attention, 对应于xt^
                flag_first = False
            else:  # dont peek current response
                x = block(mask=0, query=x, key=x, values=y, apply_pos=True, pdiff=pid_embed_data) # True: +FFN+残差+laynorm 非第一层与0~t-1的的q的attention, 对应图中Knowledge Retriever
                # mask=0，不能看到当前的response, 在Knowledge Retrever的value全为0，因此，实现了第一题只有question信息，无qa信息的目的
                # print(x[0,0,:])
                flag_first = True
        #attn=torch.stack(attn_list,dim=1)
        #x_=x_+(self.p**2)*patch_rep_
        #x_=self.Ln(x_)
        #rec_patch=self.con(torch.concat((x_,patch_rep),dim=-1))
        sim_loss=self.sim_loss(patch_mask,other_mask_.squeeze(1),qa_embed_data.detach(),mask_sim)
        #sim_loss=0.
        #rec_patch=patch_rep
        pl=cl_loss+sim_loss
        return x,pl
    
    def gene_patch_inside_mask(self,q_data,need_zp=True):
        #with torch.no_grad():
        bs,seqlen=q_data.shape[0],q_data.shape[1]
        mask=q_data.unsqueeze(-1)==q_data.unsqueeze(-2)
        #start=mask.argmax(dim=-1)
        if need_zp:
            mask=torch.tril(mask,-1)
            #end=seqlen-1-torch.argmax(torch.flip(mask,[-1]),dim=-1) # bs,seq
            zp_mask=(mask.sum(-1))>0
            mask_ind=torch.arange(seqlen).unsqueeze(0).repeat(bs,1).to(device)
            mask[zp_mask,(mask_ind[zp_mask]-1)]=True
            mask=torch.tril(mask,-1)
        else:
            mask=torch.tril(mask) # bs,seq

        #start_=torch.concat([torch.zeros(bs,1).to(device),start[:,:-1]],dim=-1)
        #start=torch.min(start,start_)
        #mask_ind=torch.arange(seqlen)[None,None,:].to(device)
        #other_mask=(mask_ind>=start.unsqueeze(-1))&(mask_ind<end.unsqueeze(-1))
        mask=mask.unsqueeze(1)
        return mask
    
    def gene_patch_mask(self,q_data):
        bs,seqlen=q_data.shape[0],q_data.shape[1]
        mask=q_data.unsqueeze(-1)==q_data.unsqueeze(-2)
        #对长为1的进行合并
        '''
        ml=mask.sum(-1)
        ml_mask=(ml==1)
        ml_mask[:,0]=False
        
        ml_mask_=torch.concat((ml_mask[:,1:],(torch.zeros(bs,1)==1).to(device)),dim=-1)
        mask[ml_mask]=mask[ml_mask] | mask[ml_mask_]
        mask[ml_mask_]=mask[ml_mask]'''

        mask=torch.tril(mask).float()
        start=mask.argmax(dim=-1)
        end=seqlen-torch.argmax(torch.flip(mask,[-1]),dim=-1) # bs,seq
        #zp_mask=start==end
        #start[zp_mask]=(start[zp_mask]-1).clamp_min(0)
        #start_=torch.concat([torch.zeros(bs,1).to(device),start[:,:-1]],dim=-1)
        #start=torch.min(start,start_)
        mask_ind=torch.arange(seqlen)[None,None,:].to(device)
        other_mask=(mask_ind>=start.unsqueeze(-1))&(mask_ind<end.unsqueeze(-1))

        patch_mask=seqlen-torch.argmax(torch.flip(other_mask.float(),[-2]),dim=-2)-1
        #patch_mask=(q_data[:,:-3]!=q_data[:,3:])&(q_data[:,:-3]!=q_data[:,2:-1])&(q_data[:,:-3]!=q_data[:,1:-2])
        #patch_mask=torch.concat((patch_mask,(torch.ones(bs,3)==1).to(device)),dim=-1)
        temp=(torch.zeros(bs,seqlen)==1).to(device)
        temp[torch.arange(bs).repeat_interleave(seqlen,0),patch_mask.view(-1)]=True
        patch_mask=temp[:,None,None,:].repeat(1,1,seqlen,1)
        patch_mask=torch.tril(patch_mask,diagonal=-1)

        other_mask=other_mask.unsqueeze(1)
        return other_mask,patch_mask


    def gene_patch_mask2(self,qa_embed_data,q_emb):
        #qa_embed_data bs,seq,dim
        seqlen=qa_embed_data.shape[1]
        patch_info=self.block_patcher(torch.concat([qa_embed_data[:,None,:,:].repeat(1,seqlen,1,1),q_emb[:,:,None,:].repeat(1,1,seqlen,1)],dim=-1)) #bs,seq,seq,dim
        #patch_info=torch.cosine_similarity(qa_embed_data[:,None,:,:].repeat(1,seqlen,1,1),q_emb[:,:,None,:].repeat(1,1,seqlen,1),dim=-1).unsqueeze(-1).repeat(1,1,1,64)
        patch_mask=self.offset_computer(patch_info) #bs,seq,seq 
        #patch_mask=self.mask_computer(patch_params)
        return patch_mask

    def compute_simple_patch_representation(self,qa_embed_data,patch_mask):
        return (qa_embed_data.unsqueeze(1)*patch_mask.unsqueeze(-1)).sum(-2,keepdim=True)/(patch_mask.sum(-1)[:,:,None,None].clamp(1))
    # mask is could be a patch

    def sim_loss(self,patch_mask,concept_patch_mask,qa_embed_data,mask_sim):
        #mean_qa_split=self.compute_simple_patch_representation(qa_embed_data,patch_mask) 
        #mean_qa_concept=self.compute_simple_patch_representation(qa_embed_data,concept_patch_mask.float())
        #sim_loss=1-torch.cosine_similarity(mean_qa_split,mean_qa_concept,dim=-1) #bs,seq,seq
        #patch_mask.register_hook(pg_hook)
        sim_loss=((0.4*torch.relu(patch_mask-concept_patch_mask.float().detach()))**2+\
                  (torch.relu(concept_patch_mask.float().detach()-patch_mask))**2).sum(-1)
        sim_loss_=sim_loss[mask_sim].mean()
        return sim_loss_
    
    def cl_loss(self,patch_rep,mask_cl):
        bs,seqlen=patch_rep.shape[0],patch_rep.shape[1]
        patch_label=torch.arange(bs).unsqueeze(1).repeat(1,seqlen).to(device)
        labels=patch_label[mask_cl]
        ys=F.normalize(patch_rep[mask_cl], dim=-1)
        # patch_select_mask is to large
        shuffle=torch.randperm(labels.shape[0])
        labels=labels[shuffle].contiguous()
        ys=ys[shuffle].contiguous()
        step=256
        loss_=0
        count_=0
        for i in range((labels.shape[0]-10)//step+1):
            loss,count=same_class_contrast_loss(labels[i*step:(i+1)*step],ys[i*step:(i+1)*step],device)
            loss_+=loss.sum()
            count_+=count
        return loss_/count_

    def cl_loss2(self,patch_rep,mask_cl,q_data):
        with torch.no_grad():
            neg_num=1
            bs,seqlen,d_model=patch_rep.shape[0],patch_rep.shape[1],patch_rep.shape[2]
            patch_label=torch.arange(bs).unsqueeze(1).repeat(1,seqlen).to(device)
            shuffle=torch.randperm(mask_cl.sum())
            l_sm=patch_label[mask_cl][shuffle]
            l_sm_mask=(l_sm.unsqueeze(-2)==l_sm.unsqueeze(-1))

            q_sm=q_data[mask_cl][shuffle]
            q_sm_mask=(q_sm.unsqueeze(-2)==q_sm.unsqueeze(-1))
            q_sm_mask=q_sm_mask&(~l_sm_mask) #去掉有关
            nu_mask,nu=torch.topk(torch.triu(q_sm_mask.float()),k=neg_num,dim=-1,sorted=False)
            nl_mask,nl=torch.topk(torch.flip(torch.tril(q_sm_mask.float()),[-1]),k=neg_num,dim=-1,sorted=False)
            nl=mask_cl.sum()-nl-1
            nindex=nu*(nu_mask!=0)+nl*(nu_mask==0)
            only_mask=(~((nu_mask!=0) | (nl_mask!=0))).sum(-1)>0

            pu=torch.argmax(torch.triu(l_sm_mask.float(),1),dim=-1)
            pl=torch.argmax(torch.tril(l_sm_mask.float(),-1),dim=-1)
            only_mask=only_mask&(l_sm_mask.sum(-1)==1)
            pindex=pu*(pu!=0)+pl*(pu==0)

        patch_rep=patch_rep[mask_cl][shuffle].contiguous()
        loss=info_nce(patch_rep,patch_rep[pindex],patch_rep[nindex.view(-1)].reshape(-1,neg_num,d_model),temperature=0.05)[~only_mask]

        
        return loss.mean()
    
    def patch_loss(self,patch_mask,concept_patch_mask,qa_embed_data,q_data,mask_cl,mask_sim):
        '''
        bs,seqlen=q_data.shape[0],q_data.shape[1]
        mean_qa_split=self.compute_simple_patch_representation(qa_embed_data,patch_mask) #bs,seq,1,dim
        mean_qa_concept=self.compute_simple_patch_representation(qa_embed_data,concept_patch_mask)
        #mean_qa2=(qa_embed_data.unsqueeze(1)*q_select_mask.unsqueeze(-1)).sum(-2,keepdim=True)/(q_select_mask.sum(-1)[:,:,None,None].clamp(1)) #bs,seq,1,dim
        #mean_qa=qa_embed_data.unsqueeze(-2)
        sim_loss=1-torch.cosine_similarity(mean_qa_split,mean_qa_concept.detach(),dim=-1) #bs,seq,seq
        #sim_loss=(sim_loss*patch_mask).sum(-1)/(patch_mask.sum(-1).clamp(1)) #bs,seq
        #sim_loss=((q_select_mask.float()-patch_mask)**2).sum(-1)
        #sim_loss=torch.cosine_similarity(mean_qa,qa_embed_data,dim=-1)+1 #bs,seq
        sim_loss=sim_loss[mask_sim].sum()
        # mask bs,seq
        patch_label=torch.arange(bs).unsqueeze(1).repeat(1,seqlen).to(device)
        labels=patch_label[patch_select_mask]
        ys=mean_qa[patch_select_mask].squeeze(-2)
        # patch_select_mask is to large
        shuffle=torch.randperm(labels.shape[0])
        labels=labels[shuffle].contiguous()
        ys=ys[shuffle].contiguous()
        step=128
        loss_=0
        for i in range((labels.shape[0]-10)//step+1):
            loss,count=same_class_contrast_loss(labels[i*step:(i+1)*step],ys[i*step:(i+1)*step],device)
            loss_+=loss.sum()'''
        
        #return sim_loss
        pass
        

    def mask_computer(self,patch_params):
        
        pass

    def offset_computer(self,patch_info):
        bs,seqlen=patch_info.shape[0],patch_info.shape[1]
        #info=self.patch_info_mlp(patch_info) #bs,seq,seq,1
        #start=info[:,:,0].unsqueeze(-1)
        #end=info[:,:,1].unsqueeze(-1)
        #indices=torch.arange(seqlen)[None,None,:].repeat(bs,seqlen,1).to(device)
        #start_logits=torch.sigmoid(indices-start)
        #start_em=gumbel_sigmoid(start_logits,hard=True)
        #end_logits=torch.sigmoid(end-indices)
        #end_em=gumbel_sigmoid(end_logits)
        #em=torch.concat([info,1-info],-1)
        #em=gumbel_sigmoid(info/1,hard=True)
        em=torch.nn.functional.gumbel_softmax(patch_info,hard=True,dim=-1)[:,:,:,1]
        em=torch.tril(em,0)
        #em=torch.tril(torch.sigmoid(info[:,:,:,0]),0)
        return em

    def get_embed(q_list):
        pass

    def select_list(self,q_data):
        bs,seqlen=q_data.shape[0],q_data.shape[1]
        sm=(q_data.unsqueeze(-1)!=0)&(q_data.unsqueeze(-2)!=0)
        mask=((q_data[:,:,None]==q_data[:,None,:])&sm).int()
        mask=torch.tril(mask,-1)
        #q_last=torch.arange(seqlen).unsqueeze(0).repeat(bs,1)
        q_last2=seqlen-torch.argmax(torch.flip(mask.float(),[-1]),dim=-1)-1

        #indice=torch.arange(bs).unsqueeze(-1).repeat(1,seqlen)
        attention_mask=torch.eye(seqlen).unsqueeze(0).repeat(bs,1,1).to(device)*sm
        #attention_mask[indice,q_last]=1
        attention_mask.scatter_(-1,q_last2.unsqueeze(-1),-1)
        #attention_mask[:,-1,:]=0
        #attention_mask=attention_mask==1
        #attention_mask=torch.tril(attention_mask.unsqueeze(-2).repeat(1,seqlen,1),-1)

        #indice=torch.arange(bs).repeat_interleave(200).to(device)
        #attention_mask2=attention_mask[indice,q_last]
        output=torch.cumsum(attention_mask,dim=-2)
        output=torch.concat([torch.zeros(bs,1,seqlen).to(device),output[:,:-1,:]],dim=-2).contiguous()
        output=torch.tril(output,-1)==1
        
        #attention_mask=torch.zeros(bs,seqlen).to(device)
        #indices=torch.arange(bs).unsqueeze(-1).repeat(1,seqlen)
        #attention_mask[indices,patch_mask]=1
        #attention_mask=attention_mask==1
        #attention_mask=torch.tril(attention_mask.unsqueeze(-2).repeat(1,seqlen,1),-1)
        return output

class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_feature,
                 d_ff, n_heads, dropout,  kq_same, emb_type,apply_posemb=0):
        super().__init__()
        """
            This is a Basic Block of Transformer paper. It containts one Multi-head attention object. Followed by layer norm and postion wise feedforward net and dropout layer.
        """
        kq_same = kq_same == 1
        # Multi-Head Attention Block
        self.masked_attn_head = MultiHeadAttention(
            d_model, d_feature, n_heads, dropout, kq_same=kq_same, emb_type=emb_type,pos_emb=apply_posemb)

        # Two layer norm layer and two droput layer
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.apply_pos_emb=apply_posemb
        if self.apply_pos_emb==7:
            self.pos_emb=LearnablePositionalEmbedding(d_model,200)



    def forward(self, mask, query, key, values, apply_pos=True, pdiff=None,other_mask=None):
        """
        Input:
            block : object of type BasicBlock(nn.Module). It contains masked_attn_head objects which is of type MultiHeadAttention(nn.Module).
            mask : 0 means, it can peek only past values. 1 means, block can peek only current and pas values
            query : Query. In transformer paper it is the input for both encoder and decoder
            key : Keys. In transformer paper it is the input for both encoder and decoder
            Values. In transformer paper it is the input for encoder and  encoded output for decoder (in masked attention part)

        Output:
            query: Input gets changed over the layer and returned.

        """

        seqlen, batch_size = query.size(1), query.size(0)
        if other_mask is None:
            nopeek_mask = np.triu(
                np.ones((1, 1, seqlen, seqlen)), k=mask).astype('uint8')
            src_mask = (torch.from_numpy(nopeek_mask) == 0).to(device)
        else:
            src_mask=other_mask

        #src_mask=torch.tril(src_mask,-10)
        #save_tensor_limited
        if self.apply_pos_emb==7:

            query=query+self.pos_emb(query)
            key=key+self.pos_emb(key)

        if mask == 0:  # If 0, zero-padding is needed.
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=True, pdiff=pdiff) # 只能看到之前的信息，当前的信息也看不到，此时会把第一行score全置0，表示第一道题看不到历史的interaction信息，第一题attn之后，对应value全0
        else:
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=False, pdiff=pdiff)

        query = query + self.dropout1((query2)) # 残差1
        query = self.layer_norm1(query) # layer norm
        if apply_pos:
            query2 = self.linear2(self.dropout( # FFN
                self.activation(self.linear1(query))))
            query = query + self.dropout2((query2)) # 残差
            query = self.layer_norm2(query) # lay norm
        return query


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d_feature, n_heads, dropout, kq_same, bias=True, emb_type="qid",pos_emb=0):
        super().__init__()
        """
        It has projection layer for getting keys, queries and values. Followed by attention and a connected layer.
        """
        self.d_model = d_model
        self.emb_type = emb_type
        if emb_type.endswith("avgpool"):
            # pooling
            #self.pool =  nn.AvgPool2d(pool_size, stride=1, padding=pool_size//2, count_include_pad=False, )
            pool_size = 3
            self.pooling =  nn.AvgPool1d(pool_size, stride=1, padding=pool_size//2, count_include_pad=False, )
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        elif emb_type.endswith("linear"):
            # linear
            self.linear = nn.Linear(d_model, d_model, bias=bias)
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        elif emb_type.startswith("qid"):
            self.d_k = d_feature
            self.h = n_heads
            self.kq_same = kq_same

            self.v_linear = nn.Linear(d_model, d_model, bias=bias)
            self.k_linear = nn.Linear(d_model, d_model, bias=bias)
            if kq_same is False:
                self.q_linear = nn.Linear(d_model, d_model, bias=bias)
            self.dropout = nn.Dropout(dropout)
            self.proj_bias = bias
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)
            self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
            torch.nn.init.xavier_uniform_(self.gammas)
        
            self.apply_posemb=pos_emb
            if pos_emb>0:
                self.sc_p=nn.Parameter(torch.zeros(1,n_heads,1,1))
                self.bias=nn.Parameter(torch.zeros(1,n_heads,1,1))
                self.bias2=nn.Parameter(torch.zeros(1,n_heads,1,1))
                self.pe=nn.Parameter(torch.zeros(1,self.d_k, 200))
                
                self.p=nn.Parameter(torch.zeros(1,))
            self._reset_parameters()


    def _reset_parameters(self):
        xavier_uniform_(self.k_linear.weight)
        xavier_uniform_(self.v_linear.weight)
        if self.kq_same is False:
            xavier_uniform_(self.q_linear.weight)

        if self.proj_bias:
            constant_(self.k_linear.bias, 0.)
            constant_(self.v_linear.bias, 0.)
            if self.kq_same is False:
                constant_(self.q_linear.bias, 0.)
            # constant_(self.attnlinear.bias, 0.)
            constant_(self.out_proj.bias, 0.)

    def forward(self, q, k, v, mask, zero_pad, pdiff=None):

        bs = q.size(0)

        if self.emb_type.endswith("avgpool"):
            # v = v.transpose(1,2)
            scores = self.pooling(v)
            concat = self.pad_zero(scores, bs, scores.shape[2], zero_pad)
            # concat = concat.transpose(1,2)#.contiguous().view(bs, -1, self.d_model)
        elif self.emb_type.endswith("linear"):
            # v = v.transpose(1,2)
            scores = self.linear(v)
            concat = self.pad_zero(scores, bs, scores.shape[2], zero_pad)
            # concat = concat.transpose(1,2)
        elif self.emb_type.startswith("qid"):
            # perform linear operation and split into h heads

            k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
            if self.kq_same is False:
                q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
            else:
                q = self.k_linear(q).view(bs, -1, self.h, self.d_k)
            v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

            # transpose to get dimensions bs * h * sl * d_model

            k = k.transpose(1, 2)
            q = q.transpose(1, 2)
            v = v.transpose(1, 2)
            # calculate attention using function we will define next
            gammas = self.gammas
            
            m = nn.Softplus()
            seqlen=q.size(2)
            if self.apply_posemb==0:
                if self.emb_type.find("pdiff") == -1:
                    pdiff = None
                scores = attention(q, k, v, self.d_k,
                            mask, self.dropout, zero_pad, gammas,pdiff,False)
            else:
            #     if self.apply_posemb==1:
            #         gammas_=(torch.arange(seqlen)[None,None,:,None]-torch.arange(seqlen)[None,None,None,:]).clamp(0)
                
            #         gammas=(get_slopes_power_of_2(self.h)[None,:,None,None]*gammas_).to(device)
            #     elif self.apply_posemb==2:
            #         gammas_=(torch.sum(mask.float(),dim=-1,keepdim=True)-torch.cumsum(mask.float(),dim=-1)).clamp(0).long().to(self.gammas.device)
                
            #         gammas=(get_slopes_power_of_2(self.h)[None,:,None,None].to(device)*gammas_.to(device))
                
                if (self.apply_posemb==6) and self.emb_type.endswith('learnable'):
                    gammas_scores_ =torch.sigmoid( (torch.matmul(q, k.transpose(-2, -1))*torch.nn.functional.softplus(self.sc_p)/(math.sqrt(self.d_k))))
                    gammas_scores_ = gammas_scores_.masked_fill(mask == 0, 0)
                    gammas_scores=torch.sum(gammas_scores_,dim=-1,keepdim=True)-torch.cumsum(gammas_scores_,dim=-1)
                    gammas_=gammas_scores
                    #bb=self.bias
                    gammas=(m(self.bias2)*gammas_).to(device)
                elif (self.apply_posemb==6):
                    gammas_scores_ =torch.sigmoid( (torch.matmul(q, k.transpose(-2, -1))*torch.nn.functional.softplus(self.sc_p)/(math.sqrt(self.d_k))))
                    gammas_scores_ = gammas_scores_.masked_fill(mask == 0, 0)
                    gammas_scores=torch.sum(gammas_scores_,dim=-1,keepdim=True)-torch.cumsum(gammas_scores_,dim=-1)
                    gammas_=gammas_scores
                    #bb=self.bias
                    #gammas=(m(self.bias2)*gammas_).to(device)

                    gammas = get_slopes_power_of_2(self.h)[None,:,None,None].to(device)*gammas_

                    #gammas = get_slopes_power_of_2(self.h)[None,:,None,None].to(device)*gammas_
                elif self.apply_posemb==8:
                    gammas_=(torch.sum(mask.detach().float(),dim=-1,keepdim=True)-torch.cumsum(mask.detach().float(),dim=-1)).clamp(0).long().to(device)
                    
                    #gammas_=(torch.arange(seqlen)[None,None,:,None]-torch.arange(seqlen)[None,None,None,:]).clamp(0)
                    #gammas_=gammas_.long().to(device)
                    gammas_init= torch.matmul(q,self.pe)
                    gc=gammas_init.gather(-1,gammas_)
                    gammas=gc

                # elif self.apply_posemb==9:
                #     gammas_scores = torch.sigmoid(torch.matmul(q, k.transpose(-2, -1))*torch.nn.functional.softplus(self.sc_p)/(math.sqrt(self.d_k))+self.bias)
                    
                #     #gammas_scores = gammas_scores.masked_fill(mask == 0, 0)
                #     effect = pad_chomp((gammas_scores).detach(),3,1,1)
                #     effect,_=torch.max(effect,dim=-1)
                #     #review_effect=1-effect
                #     #effect=(effect-2).clamp_min(0)
                #     review_effect=1/effect
                #     #print(gammas_scores[0,0,:9,:9])
                #     #print((review_effect*self.p**2)[0,0,:9,:9])
                #     #gammas_scores=torch.sigmoid(gammas_scores+(review_effect))
                #     gammas_scores=gammas_scores+review_effect
                #     gammas_scores = gammas_scores.masked_fill(mask == 0, 0)
                #     gammas_scores=torch.sum(gammas_scores,dim=-1,keepdim=True)-torch.cumsum(gammas_scores,dim=-1)
                #     gammas_=gammas_scores.masked_fill(mask == 0, 0)
                #     #bb=self.bias    
                #     #print(gammas_scores[0,0,:20,:20])
                    
                #     #gammas=(m(self.bias2)*gammas_).to(device)
                #     gammas = get_slopes_power_of_2(self.h)[None,:,None,None].to(device)*gammas_

                #print(get_slopes_power_of_2(self.h))
                scores = attention(q, k, v, self.d_k,
                                mask, self.dropout, zero_pad, gammas, pdiff,True)

            # concatenate heads and put through final linear layer
            concat = scores.transpose(1, 2).contiguous()\
                .view(bs, -1, self.d_model)

        output = self.out_proj(concat)

        return output

    def pad_zero(self, scores, bs, dim, zero_pad):
        if zero_pad:
            # # need: torch.Size([64, 1, 200]), scores: torch.Size([64, 200, 200]), v: torch.Size([64, 200, 32])
            pad_zero = torch.zeros(bs, 1, dim).to(device)
            scores = torch.cat([pad_zero, scores[:, 0:-1, :]], dim=1) # 所有v后置一位
        return scores

def save_tensor_limited(save_dir: str, tensor: torch.Tensor, max_save_num: int = 30, pref: str = 'base') -> bool:
    """
    按顺序保存tensor为pth文件，最多保存max_save_num次（默认30次），超过则终止
    
    参数：
        save_dir: 保存目录（不存在则自动创建）
        tensor: 要保存的torch.Tensor
        max_save_num: 最大保存次数，默认30
    
    返回：
        bool: 保存成功返回True，达到上限返回False
    """
    # 1. 创建保存目录（不存在则创建）
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 遍历目录下的pth文件，提取数字序号（处理"1.pth"、"10.pth"等命名）
    existing_pths = []
    # 匹配以数字开头、.pth结尾的文件名（正则：提取纯数字部分）
    pattern = re.compile(r"^(\d+)\.pth$")
    
    for file_name in os.listdir(save_dir):
        # 只处理.pth文件
        if file_name.endswith(".pth"):
            match = pattern.match(file_name)
            if match:  # 仅匹配数字命名的pth文件，忽略其他命名（如test.pth）
                seq_num = int(match.group(1))
                existing_pths.append(seq_num)
    
    # 3. 计算当前已保存次数和下一个要保存的序号
    if not existing_pths:  # 目录为空，首次保存
        next_seq = 1
    else:  # 取最大序号+1（即使序号不连续，也按最大的续存）
        next_seq = max(existing_pths) + 1
    
    # 4. 判断是否超过最大保存次数
    if (max_save_num>0) and (next_seq > max_save_num):
        print(f"⚠️ 已达到最大保存次数（{max_save_num}次），终止保存")
        return False
    
    # 5. 拼接保存路径，保存tensor
    save_path = os.path.join(save_dir,f"{next_seq}.pth")
    torch.save(tensor, save_path)
    print(f"✅ 成功保存第{next_seq}个tensor到：{save_path}")
    
    return True

def pad_chomp(x,times,step,value=0):
    list=[]
    for i in range(times):
        list.append(F.pad(x,(i*step,0),"constant", value)[:,:,:,:x.shape[-1]].contiguous())
    return torch.stack(list,-1)

def get_slopes_power_of_2(n):
    start = (2**(-2**-(math.log2(n)-3)))
    ratio = start
    return torch.tensor([start*ratio**i for i in range(n)])

def attention(q, k, v, d_k, mask, dropout, zero_pad, gamma=None, pdiff=None,need_ly=False):
    """
    This is called by Multi-head atention object to find the values.
    """
    '''
    if bias is not None:
        coff=torch.nn.functional.softplus(bias)
    else:
        coff=1'''
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # BS, 8, seqlen, seqlen
    bs, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

    if need_ly is False :
        x1 = torch.arange(seqlen).expand(seqlen, -1).to(device)
        x2 = x1.transpose(0, 1).contiguous()
    
        with torch.no_grad():
            scores_ = scores.masked_fill(mask == 0, -1e32)
            scores_ = F.softmax(scores_, dim=-1)  # BS,8,seqlen,seqlen
            scores_ = scores_ * mask.float().to(device) # 结果和上一步一样
            distcum_scores = torch.cumsum(scores_, dim=-1)  # bs, 8, sl, sl
            disttotal_scores = torch.sum(
                scores_, dim=-1, keepdim=True)  # bs, 8, sl, 1 全1
            # print(f"distotal_scores: {disttotal_scores}")
            position_effect = torch.abs(
                x1-x2)[None, None, :, :].type(torch.FloatTensor).to(device)  # 1, 1, seqlen, seqlen 位置差值
            # bs, 8, sl, sl positive distance
            dist_scores = torch.clamp(
                (disttotal_scores-distcum_scores)*position_effect, min=0.) # score <0 时，设置为0
            dist_scores = dist_scores.sqrt().detach()
        m = nn.Softplus()
        gamma = -1. * m(gamma).unsqueeze(0)  # 1,8,1,1 一个头一个gamma参数， 对应论文里的theta
        # Now after do exp(gamma*distance) and then clamp to 1e-5 to 1e5
        if pdiff == None:
            total_effect = torch.clamp(torch.clamp(
                (dist_scores*gamma).exp(), min=1e-5), max=1e5) # 对应论文公式1中的新增部分
        else:
            diff = pdiff.unsqueeze(1).expand(pdiff.shape[0], dist_scores.shape[1], pdiff.shape[1], pdiff.shape[2])
            diff = diff.sigmoid().exp()
            total_effect = torch.clamp(torch.clamp(
                (dist_scores*gamma*diff).exp(), min=1e-5), max=1e5) # 对应论文公式1中的新增部分
        scores = scores * total_effect
    else:

        scores = scores - gamma
    scores.masked_fill_(mask == 0, -1e32)
    scores = F.softmax(scores, dim=-1)  # BS,8,seqlen,seqlen
    # print(f"before zero pad scores: {scores.shape}")
    # print(zero_pad)

    # if zero_pad==True:
    #     res=save_tensor_limited("/home/q23301274/qjq/pykt/draw_review/ltkt_attention/long/",scores,-1,'short')
    #     if not res:
    #         aaa=1

    if zero_pad:
        pad_zero = torch.zeros(bs, head, 1, seqlen).to(device)
        scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2) # 第一行score置0
    # print(f"after zero pad scores: {scores}")
    scores = dropout(scores)
    output = torch.matmul(scores, v)
    # import sys
    # sys.exit()
    return output


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # Compute the positional encodings once in log space.
        pe = 0.1 * torch.randn(max_len, d_model)
        pe = pe.unsqueeze(0)
        self.weight = nn.Parameter(pe, requires_grad=True)

    def forward(self, x):
        return self.weight[:, :x.size(Dim.seq), :]  # ( 1,seq,  Feature)



class CosinePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # Compute the positional encodings once in log space.
        pe = 0.1 * torch.randn(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.weight = nn.Parameter(pe, requires_grad=False)

    def forward(self, x):
        return self.weight[:, :x.size(Dim.seq), :]  # ( 1,seq,  Feature)
