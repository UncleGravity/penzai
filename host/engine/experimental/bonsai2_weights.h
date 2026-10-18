#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace penzai::experimental::bonsai2::weights {
// Finite Q2_0 K2048/6144 image. One M16 tile consists of four contiguous port
// streams; each stream has K/128 groups of nine16-byte beats. Row order stays
// unchanged. This setup transform only rearranges source bytes; it does not
// quantize or perform activation arithmetic. On failure output may be partial.
inline bool packQ2Tile(const void *source,size_t source_bytes,uint32_t columns,
                      uint32_t rows,uint32_t first_row,void *output,size_t output_bytes) noexcept {
    if(!source||!output||(columns!=2048&&columns!=6144)||rows<16||first_row%16||
       first_row>rows-16||source_bytes!=size_t(rows)*(columns/64)*18||
       output_bytes!=size_t(columns/128)*9*64)return false;
    const auto*src=static_cast<const uint8_t*>(source);auto*dst=static_cast<uint8_t*>(output);
    const size_t row_bytes=size_t(columns/64)*18,port_bytes=size_t(columns/128)*9*16;
    for(unsigned port=0;port<4;++port)for(unsigned lane=0;lane<4;++lane)
        for(unsigned group=0;group<columns/128;++group){
            const uint8_t*blocks=src+size_t(first_row+port*4+lane)*row_bytes+group*36;
            auto*base=dst+port*port_bytes+group*144+lane*4;
            for(unsigned half=0;half<2;++half){const uint8_t*block=blocks+half*18;
                const uint16_t scale=uint16_t(block[0])|(uint16_t(block[1])<<8);
                if((scale&0x7c00)==0x7c00)return false;
                for(unsigned byte=0;byte<16;++byte)for(unsigned shift=0;shift<8;shift+=2)
                    if(((block[2+byte]>>shift)&3)==3)return false;
                std::memcpy(base+half*2,block,2);
            }
            for(unsigned sub=0;sub<4;++sub)for(unsigned part=0;part<2;++part)
                std::memcpy(base+(1+sub*2+part)*16,blocks+(sub/2)*18+2+(sub%2)*8+part*4,4);
        }
    return true;
}
} // namespace penzai::experimental::bonsai2::weights
