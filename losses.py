import torch


def prototype_loss(
    support_embeddings,
    query_embeddings,
    klasses,
    n_support,
    n_query,
):
    batch_by_n_support, emb_size = support_embeddings.shape
    batch_size = batch_by_n_support // n_support
    klass_wise_supp_embs = support_embeddings.view(
        batch_size, n_support, emb_size
    ).mean(dim=1)

    klass_wise_ref_embs = query_embeddings.view(
        batch_size, n_query, emb_size
    ).mean(dim=1)
    dist_matrix = torch.cdist(klass_wise_supp_embs, klass_wise_ref_embs, p=2.0)
    mask = klasses.reshape(1, -1) == klasses.reshape(-1, 1)
    pt1_mask = mask
    pt2_mask = ~mask
    loss_pt1 = (dist_matrix * pt1_mask).sum()

    if not pt2_mask.any():
        loss_pt2 = 0
    else:
        loss_pt2 = torch.log((torch.exp(-1 * dist_matrix) * pt2_mask).sum())
    return (loss_pt1 + loss_pt2) / ((n_support + n_query) * n_query)
