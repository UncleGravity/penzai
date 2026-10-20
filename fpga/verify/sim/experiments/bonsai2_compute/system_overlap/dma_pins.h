#pragma once
struct DmaPins {
    Vbonsai2_system_overlap_sim &d;
    CData &rst_n,&m_axi_arready,&m_axi_arvalid,&m_axi_arlen,&m_axi_arsize,&m_axi_arburst;
    QData &m_axi_araddr;
    VlWide<4> &m_axi_rdata;
    CData &m_axi_rresp,&m_axi_rlast,&m_axi_rvalid,&m_axi_rready;
    CData &m_axi_awready,&m_axi_awvalid,&m_axi_awlen,&m_axi_awsize,&m_axi_awburst;
    QData &m_axi_awaddr;
    VlWide<4> &m_axi_wdata;
    SData &m_axi_wstrb;
    CData &m_axi_wlast,&m_axi_wvalid,&m_axi_wready,&m_axi_bresp,&m_axi_bvalid,&m_axi_bready;
    explicit DmaPins(Vbonsai2_system_overlap_sim &x):d(x),rst_n(x.rst_n),
        m_axi_arready(x.m_axi_dma_arready),m_axi_arvalid(x.m_axi_dma_arvalid),m_axi_arlen(x.m_axi_dma_arlen),m_axi_arsize(x.m_axi_dma_arsize),m_axi_arburst(x.m_axi_dma_arburst),m_axi_araddr(x.m_axi_dma_araddr),m_axi_rdata(x.m_axi_dma_rdata),m_axi_rresp(x.m_axi_dma_rresp),m_axi_rlast(x.m_axi_dma_rlast),m_axi_rvalid(x.m_axi_dma_rvalid),m_axi_rready(x.m_axi_dma_rready),
        m_axi_awready(x.m_axi_dma_awready),m_axi_awvalid(x.m_axi_dma_awvalid),m_axi_awlen(x.m_axi_dma_awlen),m_axi_awsize(x.m_axi_dma_awsize),m_axi_awburst(x.m_axi_dma_awburst),m_axi_awaddr(x.m_axi_dma_awaddr),m_axi_wdata(x.m_axi_dma_wdata),m_axi_wstrb(x.m_axi_dma_wstrb),m_axi_wlast(x.m_axi_dma_wlast),m_axi_wvalid(x.m_axi_dma_wvalid),m_axi_wready(x.m_axi_dma_wready),m_axi_bresp(x.m_axi_dma_bresp),m_axi_bvalid(x.m_axi_dma_bvalid),m_axi_bready(x.m_axi_dma_bready){}
};
