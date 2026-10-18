#include "bonsai2_device.h"

#include <cstdio>
#include <cstdlib>

namespace b2 = penzai::experimental::bonsai2;
namespace dev = b2::device;
static size_t checks = 0;
static void check(bool result, const char * label) {
    ++checks;
    if (!result) { std::fprintf(stderr, "protocol check failed: %s\n", label); std::exit(1); }
}
static bool same(const dev::Request & a, const dev::Request & b) {
    return a.tag == b.tag && a.region == b.region && a.write == b.write &&
        a.byte_offset == b.byte_offset && a.token == b.token && a.block == b.block && a.data == b.data;
}
static void roundtrip(const dev::Request & request, dev::Protocol protocol = dev::Protocol::legacy_v1) {
    std::array<uint8_t, dev::encoded_bytes> encoded;
    encoded.fill(0xa5);
    check(dev::encode(request, encoded, protocol) == dev::Status::ok, "encode");
    dev::Request decoded;
    check(dev::decode(encoded.data(), encoded.size(), decoded, protocol) == dev::Status::ok && same(request, decoded),
          "canonical roundtrip");
    for (size_t i = 8 + dev::payload_bytes; i < encoded.size(); ++i)
        check(encoded[i] == 0, "zero wire padding");
}
static void extendedTests(const char * trace_path) {
    constexpr auto protocol = dev::Protocol::extended_q8_v2;
    FILE * trace = trace_path ? std::fopen(trace_path, "w") : nullptr;
    check(!trace_path || trace, "open extended RTL trace");
    bool seen[2][512][4]{};
    for (bool writing : {true, false})
        for (dev::Region region : {dev::Region::q8_input, dev::Region::q8_output})
            for (uint8_t token = 0; token < 8; ++token)
                for (uint16_t block = 0; block < 256; ++block) {
                    dev::Request request;
                    request.region=region; request.token=token; request.block=block; request.write=writing;
                    request.tag=uint32_t(region)*65536+uint32_t(token)*256+block;
                    std::array<uint8_t,34> payload;
                    for(size_t i=0;i<payload.size();++i) payload[i]=uint8_t((request.tag*37)^(i*91)^(request.tag>>(i%13)));
                    if(writing) request.data=payload;
                    dev::NativeAddress native;
                    check(dev::map(request,native,protocol)==dev::Status::ok && native.q8 &&
                        native.wave==(token/4) && native.address==block+(region==dev::Region::q8_output?256:0) &&
                        native.lane_mask==(1u<<(token%4)), "extended exact physical mapping");
                    if(writing){
                        check(!seen[native.wave][native.address][token%4], "extended mapping has no aliases");
                        seen[native.wave][native.address][token%4]=true;
                    }
                    roundtrip(request,protocol);
                    const uint64_t c=dev::control(request,protocol);
                    check(((c>>49)&63)==(block%64) && ((c>>61)&3)==(block/64) && !(c>>63), "extended split block field");
                    std::array<uint8_t,64> bytes;
                    check(dev::encode(request,bytes,protocol)==dev::Status::ok,"extended trace encode");
                    dev::Request decoded;
                    if(block>=64)check(dev::decode(bytes.data(),bytes.size(),decoded)==dev::Status::operands,"legacy rejects high block bits");
                    else {
                        std::array<uint8_t,64> legacy;
                        check(dev::encode(request,legacy)==dev::Status::ok && legacy==bytes,"low block wire compatibility requires negotiated layout");
                    }
                    if(trace){
                        std::fprintf(trace,"%016llx ",(unsigned long long)c);
                        for(int i=33;i>=0;--i)std::fprintf(trace,"%02x",request.data[size_t(i)]);
                        std::fprintf(trace," 00 ");
                        for(int i=33;i>=0;--i)std::fprintf(trace,"%02x",writing?0:payload[size_t(i)]);
                        std::fprintf(trace,"\n");
                    }
                }
    if(trace)check(std::fclose(trace)==0,"close extended RTL trace");
    for(unsigned wave=0;wave<2;++wave)for(unsigned address=0;address<512;++address)for(unsigned lane=0;lane<4;++lane)
        check(seen[wave][address][lane],"extended mapping covers every native Q8 record");
    dev::Request request;request.region=dev::Region::q8_output;request.block=256;
    std::array<uint8_t,64> bytes;bytes.fill(0xa5);const auto original_bytes=bytes;
    dev::NativeAddress mapped;mapped.address=999;
    check(dev::encode(request,bytes,protocol)==dev::Status::bounds&&bytes==original_bytes,"extended one past leaves encoding unchanged");
    check(dev::map(request,mapped,protocol)==dev::Status::bounds&&mapped.address==999,"extended one past leaves mapping unchanged");
    request.block=65535;check(dev::validate(request,protocol)==dev::Status::bounds,"extended wide block rejected");
    request.block=0;request.token=8;check(dev::validate(request,protocol)==dev::Status::bounds,"extended token limit");
    request.token=0;check(dev::map(request,mapped)==dev::Status::ok&&mapped.address==64,"default remains legacy output base");
    check(dev::map(request,mapped,protocol)==dev::Status::ok&&mapped.address==256,"explicit extended output base");
    check(dev::validate(request,dev::Protocol(3))==dev::Status::operands,"unknown protocol rejected");
    for(auto region:{dev::Region::query,dev::Region::residual,dev::Region::q8_input,dev::Region::q8_output}){
        request={};request.region=region;
        check(dev::encode(request,bytes,protocol)==dev::Status::ok,"mutation setup");
        for(unsigned bit:{61u,62u,63u}){
            auto mutation=bytes;mutation[7]|=uint8_t(1u<<(bit-56));
            dev::Request output;output.tag=0xdeadbeef;const auto saved=output;
            const auto status=dev::decode(mutation.data(),mutation.size(),output,protocol);
            if(region==dev::Region::query||region==dev::Region::residual||bit==63)
                check(status==dev::Status::operands&&same(output,saved),"reserved extended bit rejection preserves output");
            else check(status==dev::Status::ok&&output.block==(1u<<(bit-55)),"extended high bit accepted only for Q8");
            check(dev::decode(mutation.data(),mutation.size(),output)==dev::Status::operands,"legacy reserves each high bit");
        }
    }
}
int main(int argc,char **argv) {
    check(argc<=2,"usage: bonsai2-device-test [extended-RTL-trace]");
    for (dev::Region region : {dev::Region::query, dev::Region::residual}) {
        const uint32_t capacity = region == dev::Region::query ? dev::query_capacity : dev::residual_capacity;
        for (uint32_t offset = 0; offset < capacity; offset += 16) {
            dev::Request request;
            request.tag = offset ^ 0x13572468;
            request.region = region;
            request.byte_offset = offset;
            dev::NativeAddress mapped;
            check(dev::map(request, mapped) == dev::Status::ok && !mapped.q8 && mapped.lane_mask == 15 &&
                (uint32_t(mapped.address) * 2 + mapped.wave) * 16 == offset, "raw bijection");
            roundtrip(request);
            request.write = true;
            for (size_t i = 0; i < 16; ++i) request.data[i] = uint8_t(offset / 16 + i * 13);
            roundtrip(request);
        }
        dev::Request bad;
        bad.region = region;
        bad.byte_offset = capacity;
        check(dev::validate(bad) == dev::Status::bounds, "raw endpoint");
        bad.byte_offset = UINT32_MAX;
        check(dev::validate(bad) == dev::Status::alignment, "alignment before bounds");
        bad.token = 1;
        check(dev::validate(bad) == dev::Status::operands, "operands before alignment");
        bad = {};
        bad.region = region;
        bad.write = true;
        bad.data[16] = 1;
        check(dev::validate(bad) == dev::Status::operands, "raw high payload");
    }
    for (dev::Region region : {dev::Region::q8_input, dev::Region::q8_output})
        for (uint8_t token = 0; token < 8; ++token)
            for (uint8_t block = 0; block < 64; ++block) {
                dev::Request request;
                request.region = region; request.token = token; request.block = block;
                request.tag = uint32_t(token) * 64 + block;
                dev::NativeAddress mapped;
                check(dev::map(request, mapped) == dev::Status::ok && mapped.q8 &&
                    mapped.wave == (token >= 4) && mapped.lane_mask == (1u << (token & 3)) &&
                    mapped.address == (region == dev::Region::q8_input ? 0 : 64) + block, "Q8 mapping");
                roundtrip(request);
                request.write = true;
                for (size_t i = 0; i < request.data.size(); ++i) request.data[i] = uint8_t(i + token * 17 + block);
                roundtrip(request);
            }
    dev::Request bad;
    bad.region = dev::Region::q8_input; bad.byte_offset = 16;
    check(dev::validate(bad) == dev::Status::operands, "Q8 raw offset forbidden");
    bad.byte_offset = 0; bad.token = 8;
    check(dev::validate(bad) == dev::Status::bounds, "Q8 token bound before encoding");
    bad.token = 0; bad.block = 64;
    check(dev::validate(bad) == dev::Status::bounds, "Q8 view block bound");
    bad = {}; bad.data[0] = 1;
    check(dev::validate(bad) == dev::Status::operands, "read payload forbidden");
    bad = {}; bad.region = static_cast<dev::Region>(4);
    check(dev::validate(bad) == dev::Status::operands, "invalid region");

    dev::Request request;
    request.tag = 0x12345678; request.region = dev::Region::q8_output;
    request.write = true; request.token = 7; request.block = 63;
    for (size_t i = 0; i < request.data.size(); ++i) request.data[i] = uint8_t(i);
    const uint64_t expected = 0x12345678ull | (63ull << 49) | (7ull << 55) | (3ull << 58) | (1ull << 60);
    check(dev::control(request) == expected, "control bit positions");
    std::array<uint8_t, dev::encoded_bytes> wire{};
    check(dev::encode(request, wire) == dev::Status::ok && wire[0] == 0x78 && wire[3] == 0x12 &&
          wire[8] == 0 && wire[41] == 33, "LE control and payload");
    dev::Request unchanged;
    unchanged.tag = 0xdeadbeef;
    const dev::Request original = unchanged;
    for (size_t i = 42; i < 64; ++i) {
        auto mutation = wire; mutation[i] = 1;
        check(dev::decode(mutation.data(), mutation.size(), unchanged) == dev::Status::operands &&
              same(unchanged, original), "padding rejection is nonmutating");
    }
    auto mutation = wire; mutation[7] |= 0x20;
    check(dev::decode(mutation.data(), mutation.size(), unchanged) == dev::Status::operands, "reserved control bits");
    check(dev::decode(wire.data(), 63, unchanged) == dev::Status::operands, "wire length");
    check(dev::decode(nullptr, 64, unchanged) == dev::Status::operands, "null wire");
    auto previous = wire;
    check(dev::encode(bad, wire) == dev::Status::operands && wire == previous, "failed encode leaves output");

    size_t segments = 0, beats = 0;
    for (dev::Region region : {dev::Region::query, dev::Region::residual})
        for (dev::Direction direction : {dev::Direction::load, dev::Direction::store})
            for (uint32_t page_offset = 0; page_offset < 4096; page_offset += 16)
                for (uint32_t length : {16u, 64u, 4096u, 4160u, 8192u, 16384u}) {
                    const dev::DdrTransfer transfer{direction, region, 0x123000 + page_offset, 16, length};
                    dev::Segments iterator;
                    check(iterator.reset(transfer) == dev::DdrError::ok, "DDR plan");
                    dev::DdrSegment segment;
                    uint32_t offset = 0;
                    while (iterator.next(segment)) {
                        ++segments;
                        check(segment.external_address == transfer.external_address + offset &&
                            segment.scratch_offset == transfer.scratch_offset + offset && segment.byte_count > 0 &&
                            segment.byte_count <= 4096 && !(segment.byte_count & 15) &&
                            (segment.external_address & 4095) + segment.byte_count <= 4096 &&
                            uint32_t(segment.beats_minus_one) + 1 == segment.byte_count / 16, "DDR exact burst geometry");
                        for (uint16_t i = 0; i < segment.byte_count / 16; ++i) {
                            ++beats;
                            std::array<uint8_t, 16> payload{}; payload.fill(uint8_t(i));
                            dev::Request beat;
                            check(dev::beatRequest(segment, i, i, payload, beat) == dev::DdrError::ok &&
                                dev::validate(beat) == dev::Status::ok && beat.region == region &&
                                beat.byte_offset == segment.scratch_offset + i * 16 &&
                                beat.write == (direction == dev::Direction::load) &&
                                beat.data[0] == (beat.write ? uint8_t(i) : 0), "DDR beat request");
                        }
                        offset += segment.byte_count;
                    }
                    check(offset == length, "DDR exact unpadded coverage");
                }
    check(dev::validate(dev::DdrTransfer{dev::Direction::load, dev::Region::q8_input, 0, 0, 16}) ==
        dev::DdrError::region, "Q8 arbitrary DDR forbidden");
    check(dev::validate(dev::DdrTransfer{dev::Direction::load, dev::Region::query, (1ull << 40) - 16, 0, 32}) ==
        dev::DdrError::external_bounds, "40-bit end overflow");
    check(dev::validate(dev::DdrTransfer{dev::Direction::load, dev::Region::query, UINT64_MAX - 15, 0, 16}) ==
        dev::DdrError::external_bounds, "64-bit overflow rejected");
    check(dev::validate(dev::DdrTransfer{dev::Direction::load, dev::Region::residual, 0, 65520, 32}) ==
        dev::DdrError::scratch_bounds, "scratch transfer overflow");
    check(dev::validate(dev::DdrTransfer{dev::Direction::load, dev::Region::query, 0, 0, 0}) ==
        dev::DdrError::zero_length, "zero DDR length");
    dev::Segments iterator;
    check(iterator.reset({dev::Direction::load, dev::Region::query, 4080, 0, 64}) == dev::DdrError::ok, "iterator setup");
    check(iterator.reset({dev::Direction::load, dev::Region::query, 1, 0, 64}) == dev::DdrError::alignment,
          "invalid reset rejected");
    dev::DdrSegment segment;
    check(iterator.next(segment) && segment.external_address == 4080 && segment.byte_count == 16,
          "invalid reset preserves plan");
    segment.beats_minus_one = 1;
    std::array<uint8_t, 16> payload{};
    check(dev::beatRequest(segment, 0, 0, payload, unchanged) == dev::DdrError::segment && same(unchanged, original),
          "forged segment nonmutating rejection");

    size_t count = 0;
    const auto * inventory = dev::capabilities(count);
    check(count == size_t(dev::Capability::count), "finite capability inventory");
    dev::CapabilityMask needed = dev::ioRequirements();
    for (uint8_t stage = 0; stage <= uint8_t(b2::Stage::residual); ++stage)
        for (b2::StatePrecision precision : {b2::StatePrecision::f16, b2::StatePrecision::q16_row}) {
            const auto mask = dev::requirements(b2::Stage(stage), precision);
            check(mask != 0 && dev::shapeContract(b2::Stage(stage))[0] != 0, "every bounded stage covered");
            needed |= mask;
        }
    for (size_t i = 0; i < count; ++i)
        check(size_t(inventory[i].capability) == i && (needed & dev::bit(inventory[i].capability)) &&
            inventory[i].name[0] && inventory[i].gap[0], "no orphan capability or missing gap");
    check(dev::requirements(b2::Stage::recurrent, b2::StatePrecision::f32) == 0 &&
        dev::requirements(b2::Stage(255), b2::StatePrecision::f16) == 0 &&
        dev::bit(dev::Capability(255)) == 0, "unsupported capability inputs fail closed");
    extendedTests(argc==2?argv[1]:nullptr);
    std::printf("{\"status\":\"pass\",\"checks\":%zu,\"segments\":%zu,\"beats\":%zu,\"capabilities\":%zu,\"q8_v2_records\":4096}\n",
        checks, segments, beats, count);
}
