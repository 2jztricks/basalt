// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/log.hpp"
#include <array>
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/draft_batch_collect.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

namespace ns_hint {
void arm(const void*, size_t, int);
void disarm() noexcept;
struct Guard {
    Guard(const void* p,size_t bytes,int n) { arm(p,bytes,n); }
    ~Guard() { disarm(); }
};
}
#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

#include <stdexcept>
#include <cstdio>
#include <cstdlib>
namespace basalt::spec {
thread_local float ns_prob[3], ns_orig[3];
thread_local int ns_prob_n=0, ns_prob_mode=0;
}
namespace basalt::models::mistral5 {
// Proposal confidence experiment in a single-session research build.
// The verifier sees the original draft token IDs and performs its own sampling.
extern thread_local int64_t ns_last_draw_position;
namespace {
// Diagnostic builds can audit the single-row refill before measuring its removal.
#ifdef BASALT_M5_ANCHOR_TRIAL
constexpr int kAnchorTrial = BASALT_M5_ANCHOR_TRIAL;
#else
constexpr int kAnchorTrial = 0;
#endif
static_assert(kAnchorTrial >= 0 && kAnchorTrial <= 2);

using AnchorBytes = std::array<uint8_t, kv_row_bytes(KvFmt::Bf16) + kIdxRowBytes>;
bool read_anchor(const SdsaCache& c, int64_t row, cudaStream_t stream, AnchorBytes& bytes) {
    constexpr size_t kv = kv_row_bytes(KvFmt::Bf16);
    return cudaStreamSynchronize(stream) == cudaSuccess &&
           cudaMemcpy(bytes.data(), c.kv + row * kv_stride(c), kv, cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(bytes.data() + kv, c.idx + row * idx_stride(c), kIdxRowBytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

int confidence_trial() {
    static const int mode=[](){
        const char* p=std::getenv("NS_CALIB");
        const int v=p ? std::atoi(p):0;
        if(v<0 || v>2)throw std::runtime_error("invalid confidence trial");
        std::fprintf(stderr,"NS_CALIB mode=%d\n",v);
        return v;
    }();
    return mode;
}
thread_local int64_t pending_offset=-1;
static unsigned sample_bin(uint64_t seed, uint64_t counter) {
    uint32_t a=uint32_t(counter),b=uint32_t(counter>>32),c=uint32_t(seed),d=uint32_t(seed>>32);
    for(uint32_t r=0;r<10;++r) {
        const uint64_t u=0x9E3779B9ull*a,v=0xBB67AE85ull*c;
        a=uint32_t(v>>32)^b^r; c=uint32_t(u>>32)^d;
        b=uint32_t(v); d=uint32_t(u);
    }
    return a>>27;
}
static float calibrate(float p,int mode,uint64_t seed,uint64_t index) {
    static constexpr float table[33][65]={{0.0590540f,0.0724475f,0.0822412f,0.0891859f,0.0940463f,0.0981312f,0.1024734f,0.1076151f,0.1138764f,0.1213642f,0.1299410f,0.1392864f,0.1490074f,0.1585031f,0.1674457f,0.1755217f,0.1828643f,0.1896976f,0.1956975f,0.2013739f,0.2071091f,0.2135495f,0.2214905f,0.2311945f,0.2428759f,0.2565854f,0.2720352f,0.2887926f,0.3063915f,0.3245549f,0.3429910f,0.3606478f,0.3765808f,0.3898660f,0.3998665f,0.4064974f,0.4107279f,0.4133808f,0.4153647f,0.4181013f,0.4232256f,0.4318535f,0.4435813f,0.4585937f,0.4755118f,0.4932388f,0.5108855f,0.5279891f,0.5445464f,0.5608886f,0.5774891f,0.5948120f,0.6132728f,0.6333022f,0.6554111f,0.6801007f,0.7075173f,0.7370135f,0.7670508f,0.7957018f,0.8214038f,0.8433829f,0.8615948f,0.8764312f,0.8884467f},{0.0503791f,0.0632472f,0.0738019f,0.0834569f,0.0934314f,0.1045219f,0.1169664f,0.1304414f,0.1442179f,0.1574372f,0.1694152f,0.1798834f,0.1891057f,0.1978374f,0.2071166f,0.2179191f,0.2307775f,0.2455157f,0.2612312f,0.2765401f,0.2899556f,0.3002338f,0.3065948f,0.3088438f,0.3088438f,0.3088438f,0.3088438f,0.3088438f,0.3088438f,0.3105007f,0.3276974f,0.3512210f,0.3785943f,0.4066207f,0.4322052f,0.4530015f,0.4677494f,0.4763443f,0.4797344f,0.4797344f,0.4797344f,0.4797344f,0.4802294f,0.4860322f,0.4958893f,0.5099705f,0.5283459f,0.5509502f,0.5773203f,0.6063051f,0.6360572f,0.6644622f,0.6898362f,0.7115370f,0.7302226f,0.7476313f,0.7658526f,0.7862974f,0.8089689f,0.8325954f,0.8554578f,0.8761884f,0.8940850f,0.9090172f,0.9211909f},{0.0520689f,0.0652800f,0.0762134f,0.0862077f,0.0963783f,0.1074334f,0.1195740f,0.1324951f,0.1455191f,0.1578444f,0.1688379f,0.1782799f,0.1864861f,0.1942541f,0.2026323f,0.2125620f,0.2245154f,0.2382816f,0.2530001f,0.2674197f,0.2802445f,0.2904196f,0.2972957f,0.3007140f,0.3010854f,0.3010854f,0.3010854f,0.3010854f,0.3025954f,0.3134118f,0.3308987f,0.3540823f,0.3806942f,0.4077710f,0.4323952f,0.4523108f,0.4662808f,0.4742030f,0.4770444f,0.4770444f,0.4770444f,0.4770444f,0.4771177f,0.4831099f,0.4930559f,0.5069494f,0.5246888f,0.5461145f,0.5708373f,0.5979964f,0.6261942f,0.6537650f,0.6792998f,0.7021659f,0.7227761f,0.7424521f,0.7628196f,0.7849223f,0.8086019f,0.8326416f,0.8555054f,0.8760248f,0.8936469f,0.9083282f,0.9203146f},{0.0543204f,0.0679744f,0.0792737f,0.0894421f,0.0994862f,0.1100591f,0.1213857f,0.1332526f,0.1451038f,0.1562499f,0.1661418f,0.1746153f,0.1820121f,0.1891169f,0.1969134f,0.2062345f,0.2174432f,0.2302811f,0.2439503f,0.2573722f,0.2694869f,0.2794694f,0.2868326f,0.2914725f,0.2937302f,0.2944875f,0.2952176f,0.2978588f,0.3044237f,0.3164171f,0.3342835f,0.3571403f,0.3829303f,0.4089357f,0.4324409f,0.4513123f,0.4643703f,0.4715451f,0.4738407f,0.4738407f,0.4738407f,0.4738407f,0.4741009f,0.4804799f,0.4906941f,0.5045391f,0.5217107f,0.5419202f,0.5648237f,0.5898441f,0.6160611f,0.6423241f,0.6675856f,0.6912993f,0.7136752f,0.7356152f,0.7582408f,0.7821704f,0.8070333f,0.8316380f,0.8546222f,0.8750186f,0.8924281f,0.9068984f,0.9187191f},{0.0569242f,0.0710470f,0.0826236f,0.0927441f,0.1023187f,0.1119835f,0.1220427f,0.1324382f,0.1427992f,0.1526030f,0.1614173f,0.1691316f,0.1760727f,0.1829387f,0.1905628f,0.1995995f,0.2102666f,0.2222598f,0.2348687f,0.2472220f,0.2585293f,0.2682250f,0.2760090f,0.2818493f,0.2860242f,0.2892184f,0.2925995f,0.2977438f,0.3063212f,0.3195931f,0.3379171f,0.3604893f,0.3854523f,0.4103313f,0.4326236f,0.4503426f,0.4623974f,0.4687779f,0.4705401f,0.4705401f,0.4705401f,0.4705401f,0.4714052f,0.4782948f,0.4889018f,0.5028206f,0.5195321f,0.5385955f,0.5596802f,0.5824571f,0.6064622f,0.6310707f,0.6556468f,0.6798022f,0.7036100f,0.7275921f,0.7523721f,0.7781228f,0.8042276f,0.8294874f,0.8526881f,0.8730477f,0.8903137f,0.9046236f,0.9163119f},{0.0595393f,0.0740646f,0.0857549f,0.0955701f,0.1043504f,0.1127570f,0.1212208f,0.1298893f,0.1386262f,0.1471156f,0.1550581f,0.1623768f,0.1693256f,0.1764338f,0.1843063f,0.1933689f,0.2036824f,0.2149137f,0.2264694f,0.2377115f,0.2481380f,0.2574576f,0.2655712f,0.2725336f,0.2785709f,0.2841747f,0.2902038f,0.2978675f,0.3084891f,0.3230834f,0.3419136f,0.3642397f,0.3883864f,0.4121113f,0.4331285f,0.4496173f,0.4606021f,0.4661565f,0.4673981f,0.4673981f,0.4673981f,0.4673981f,0.4690910f,0.4765407f,0.4876036f,0.5016886f,0.5180697f,0.5361477f,0.5555761f,0.5762209f,0.5980125f,0.6208103f,0.6443921f,0.6685751f,0.6933680f,0.7189851f,0.7456057f,0.7729818f,0.8002454f,0.8261612f,0.8496268f,0.8700147f,0.8871999f,0.9014005f,0.9129943f},{0.0617311f,0.0764899f,0.0880624f,0.0973032f,0.1050240f,0.1119536f,0.1186879f,0.1256102f,0.1328409f,0.1402786f,0.1477418f,0.1551434f,0.1625972f,0.1703943f,0.1788611f,0.1881786f,0.1982659f,0.2087914f,0.2193068f,0.2294221f,0.2389254f,0.2477963f,0.2561381f,0.2641013f,0.2718751f,0.2797727f,0.2883546f,0.2984676f,0.3110902f,0.3269877f,0.3463195f,0.3683941f,0.3917024f,0.4142254f,0.4338979f,0.4490819f,0.4589403f,0.4636490f,0.4643904f,0.4643904f,0.4643904f,0.4643904f,0.4670405f,0.4750501f,0.4865848f,0.5008988f,0.5170880f,0.5344065f,0.5524727f,0.5712897f,0.5910949f,0.6121481f,0.6345944f,0.6584658f,0.6837660f,0.7104901f,0.7384654f,0.7670933f,0.7952828f,0.8217475f,0.8454574f,0.8658984f,0.8830437f,0.8971765f,0.9087112f},{0.0630415f,0.0777628f,0.0889333f,0.0973503f,0.1038472f,0.1092603f,0.1143708f,0.1197995f,0.1259063f,0.1327709f,0.1402799f,0.1482754f,0.1566742f,0.1654902f,0.1747613f,0.1844431f,0.1943492f,0.2041872f,0.2136759f,0.2226748f,0.2312462f,0.2396201f,0.2480883f,0.2568994f,0.2662240f,0.2762231f,0.2871824f,0.2995999f,0.3141097f,0.3312187f,0.3509688f,0.3727037f,0.3950726f,0.4162810f,0.4344971f,0.4482860f,0.4569710f,0.4608425f,0.4611417f,0.4611417f,0.4611417f,0.4611417f,0.4649921f,0.4735622f,0.4855741f,0.5001675f,0.5163042f,0.5331223f,0.5502005f,0.5676270f,0.5858532f,0.6054315f,0.6267901f,0.6501445f,0.6755250f,0.7027934f,0.7315389f,0.7609172f,0.7896749f,0.8164793f,0.8403387f,0.8608082f,0.8779240f,0.8920129f,0.9035160f},{0.0630918f,0.0774239f,0.0878879f,0.0952896f,0.1005356f,0.1045940f,0.1084244f,0.1128488f,0.1184106f,0.1253021f,0.1334092f,0.1424468f,0.1521020f,0.1621090f,0.1722429f,0.1822773f,0.1919677f,0.2010971f,0.2095669f,0.2174755f,0.2251311f,0.2329782f,0.2414715f,0.2509526f,0.2615920f,0.2734343f,0.2865256f,0.3010343f,0.3172478f,0.3353975f,0.3553881f,0.3765884f,0.3978103f,0.4175028f,0.4340952f,0.4463852f,0.4538781f,0.4569832f,0.4569832f,0.4569832f,0.4569832f,0.4572025f,0.4626304f,0.4718232f,0.4843563f,0.4992959f,0.5155213f,0.5320978f,0.5485771f,0.5650971f,0.5822408f,0.6007432f,0.6212124f,0.6439862f,0.6691241f,0.6964238f,0.7253516f,0.7549375f,0.7838465f,0.8107211f,0.8345840f,0.8550190f,0.8720895f,0.8861425f,0.8976325f},{0.0617058f,0.0752711f,0.0847582f,0.0910533f,0.0951752f,0.0982203f,0.1012841f,0.1053212f,0.1109770f,0.1184784f,0.1276489f,0.1380412f,0.1491082f,0.1603283f,0.1712571f,0.1815379f,0.1909152f,0.1992792f,0.2067212f,0.2135624f,0.2203206f,0.2276132f,0.2360240f,0.2459759f,0.2576566f,0.2710320f,0.2859505f,0.3022748f,0.3199421f,0.3388848f,0.3588475f,0.3792180f,0.3989884f,0.4168880f,0.4316519f,0.4423506f,0.4486930f,0.4511999f,0.4511999f,0.4511999f,0.4511999f,0.4534058f,0.4597082f,0.4696880f,0.4828635f,0.4982606f,0.5147238f,0.5312933f,0.5475187f,0.5635726f,0.5801085f,0.5979501f,0.6177862f,0.6400058f,0.6646839f,0.6916055f,0.7202148f,0.7495281f,0.7782083f,0.8048996f,0.8286230f,0.8489576f,0.8659627f,0.8799834f,0.8914748f},{0.0590122f,0.0714956f,0.0798395f,0.0850701f,0.0883296f,0.0908063f,0.0936632f,0.0979042f,0.1041982f,0.1127468f,0.1232771f,0.1351720f,0.1476650f,0.1600101f,0.1715866f,0.1819523f,0.1908807f,0.1983930f,0.2047742f,0.2105493f,0.2164107f,0.2231072f,0.2313176f,0.2415312f,0.2539629f,0.2685340f,0.2849353f,0.3027506f,0.3215667f,0.3409967f,0.3606037f,0.3797925f,0.3977606f,0.4135647f,0.4263017f,0.4353614f,0.4406745f,0.4428553f,0.4431488f,0.4431754f,0.4445691f,0.4486402f,0.4561426f,0.4671716f,0.4811935f,0.4972145f,0.5140801f,0.5308449f,0.5470837f,0.5630022f,0.5792862f,0.5967804f,0.6161782f,0.6378659f,0.6619247f,0.6881708f,0.7161074f,0.7448213f,0.7730289f,0.7993898f,0.8229055f,0.8431221f,0.8600706f,0.8740783f,0.8855919f},{0.0554552f,0.0666986f,0.0738970f,0.0782425f,0.0809785f,0.0833279f,0.0864475f,0.0913199f,0.0985867f,0.1083996f,0.1203888f,0.1337808f,0.1476105f,0.1609331f,0.1729803f,0.1832562f,0.1915900f,0.1981508f,0.2034176f,0.2081030f,0.2130450f,0.2190902f,0.2269825f,0.2372609f,0.2501707f,0.2656095f,0.2831429f,0.3021025f,0.3217348f,0.3413257f,0.3602457f,0.3779176f,0.3937668f,0.4072198f,0.4177877f,0.4252221f,0.4296896f,0.4318737f,0.4329252f,0.4342549f,0.4372462f,0.4429816f,0.4520456f,0.4644282f,0.4795451f,0.4963940f,0.5138407f,0.5309763f,0.5474163f,0.5633972f,0.5796128f,0.5968880f,0.6158818f,0.6369600f,0.6602288f,0.6855858f,0.7126562f,0.7406459f,0.7683410f,0.7944006f,0.8177762f,0.8379528f,0.8549151f,0.8689648f,0.8805386f},{0.0516724f,0.0617260f,0.0679514f,0.0716917f,0.0742453f,0.0768115f,0.0804850f,0.0861877f,0.0945185f,0.1055895f,0.1189591f,0.1337248f,0.1487424f,0.1628815f,0.1752380f,0.1852759f,0.1928937f,0.1984159f,0.2025142f,0.2060772f,0.2100694f,0.2154117f,0.2228911f,0.2330798f,0.2462467f,0.2622732f,0.2806193f,0.3003913f,0.3205187f,0.3399741f,0.3579400f,0.3738593f,0.3873937f,0.3983602f,0.4067125f,0.4125908f,0.4164055f,0.4188900f,0.4210602f,0.4240741f,0.4290303f,0.4367649f,0.4476862f,0.4616790f,0.4781139f,0.4959863f,0.5141880f,0.5318484f,0.5486167f,0.5647430f,0.5809051f,0.5978880f,0.6163151f,0.6365605f,0.6588101f,0.6831089f,0.7092548f,0.7365895f,0.7639439f,0.7899262f,0.8133866f,0.8337157f,0.8508385f,0.8650316f,0.8767282f},{0.0482865f,0.0573843f,0.0629335f,0.0663825f,0.0690347f,0.0720239f,0.0763557f,0.0828822f,0.0921709f,0.1043250f,0.1188720f,0.1348152f,0.1508514f,0.1656687f,0.1782248f,0.1879404f,0.1947815f,0.1992260f,0.2021334f,0.2045614f,0.2075912f,0.2122063f,0.2192222f,0.2292281f,0.2425029f,0.2589059f,0.2778013f,0.2980980f,0.3184477f,0.3375472f,0.3544123f,0.3685085f,0.3797209f,0.3882397f,0.3944515f,0.3988832f,0.4021902f,0.4051503f,0.4086317f,0.4135214f,0.4206188f,0.4305062f,0.4434169f,0.4591399f,0.4770117f,0.4960339f,0.5151230f,0.5334313f,0.5506131f,0.5668943f,0.5829037f,0.5993770f,0.6169292f,0.6360061f,0.6569561f,0.6800486f,0.7053006f,0.7321857f,0.7595277f,0.7858060f,0.8097007f,0.8304669f,0.8479592f,0.8624361f,0.8743406f},{0.0457295f,0.0542090f,0.0594192f,0.0628602f,0.0658018f,0.0692939f,0.0742510f,0.0814653f,0.0914945f,0.1044676f,0.1199252f,0.1368182f,0.1537096f,0.1691112f,0.1818324f,0.1912342f,0.1973328f,0.2007446f,0.2025059f,0.2038369f,0.2059338f,0.2098399f,0.2163917f,0.2261812f,0.2394787f,0.2561089f,0.2753458f,0.2959333f,0.3162997f,0.3349227f,0.3506882f,0.3630836f,0.3721815f,0.3784893f,0.3827704f,0.3859021f,0.3887739f,0.3922194f,0.3969782f,0.4036824f,0.4128418f,0.4247918f,0.4396017f,0.4569808f,0.4762494f,0.4964271f,0.5164519f,0.5354771f,0.5531202f,0.5695333f,0.5852564f,0.6009691f,0.6173138f,0.6348788f,0.6542610f,0.6760297f,0.7004636f,0.7271610f,0.7548793f,0.7818829f,0.8066046f,0.8281222f,0.8462112f,0.8611229f,0.8733270f},{0.0441914f,0.0524086f,0.0575895f,0.0612386f,0.0645716f,0.0685562f,0.0740291f,0.0817398f,0.0922562f,0.1057604f,0.1218447f,0.1394521f,0.1570481f,0.1729840f,0.1859131f,0.1951129f,0.2006185f,0.2031539f,0.2039090f,0.2042560f,0.2055050f,0.2087638f,0.2148896f,0.2244667f,0.2377394f,0.2544849f,0.2738951f,0.2945877f,0.3148331f,0.3329597f,0.3477666f,0.3587596f,0.3661455f,0.3706611f,0.3733534f,0.3753784f,0.3778326f,0.3816229f,0.3874061f,0.3956095f,0.4064916f,0.4201673f,0.4365621f,0.4553267f,0.4757843f,0.4969840f,0.5178828f,0.5376136f,0.5557194f,0.5722335f,0.5875733f,0.6023540f,0.6172703f,0.6331021f,0.6507547f,0.6711533f,0.6948740f,0.7216367f,0.7500833f,0.7781874f,0.8040689f,0.8265951f,0.8454603f,0.8609222f,0.8734944f},{0.0436828f,0.0519643f,0.0573709f,0.0613766f,0.0651365f,0.0695488f,0.0753932f,0.0833951f,0.0941466f,0.1078986f,0.1243230f,0.1423990f,0.1605424f,0.1769770f,0.1902056f,0.1993991f,0.2045697f,0.2065016f,0.2065016f,0.2065016f,0.2066047f,0.2093153f,0.2150754f,0.2244593f,0.2376741f,0.2544418f,0.2738855f,0.2945419f,0.3145938f,0.3322922f,0.3463925f,0.3564106f,0.3626250f,0.3658996f,0.3674494f,0.3686136f,0.3706473f,0.3745423f,0.3809320f,0.3901166f,0.4021723f,0.4170427f,0.4345414f,0.4542796f,0.4755952f,0.4975698f,0.5191741f,0.5395063f,0.5580149f,0.5745936f,0.5895222f,0.6033469f,0.6168180f,0.6309173f,0.6468732f,0.6659867f,0.6891480f,0.7161947f,0.7456190f,0.7750549f,0.8022736f,0.8259235f,0.8456287f,0.8616700f,0.8746187f},{0.0441421f,0.0527772f,0.0586211f,0.0630893f,0.0672747f,0.0720223f,0.0780772f,0.0861583f,0.0968911f,0.1106012f,0.1270581f,0.1453162f,0.1637992f,0.1806556f,0.1942637f,0.2036761f,0.2088379f,0.2105308f,0.2105308f,0.2105308f,0.2105308f,0.2115115f,0.2169857f,0.2262076f,0.2393453f,0.2560660f,0.2754428f,0.2959775f,0.3158328f,0.3332474f,0.3469684f,0.3565090f,0.3621559f,0.3647994f,0.3657045f,0.3662879f,0.3678987f,0.3716126f,0.3780989f,0.3876266f,0.4001863f,0.4156227f,0.4336771f,0.4539329f,0.4757356f,0.4981845f,0.5202501f,0.5409913f,0.5597689f,0.5763521f,0.5908986f,0.6038905f,0.6161219f,0.6287482f,0.6432875f,0.6613895f,0.6842380f,0.7117672f,0.7422946f,0.7731006f,0.8016191f,0.8263097f,0.8467564f,0.8632838f,0.8765299f},{0.0455173f,0.0547739f,0.0612511f,0.0662764f,0.0708759f,0.0758541f,0.0819415f,0.0898678f,0.1002985f,0.1136357f,0.1297560f,0.1478243f,0.1663332f,0.1834267f,0.1974075f,0.2072169f,0.2126943f,0.2145508f,0.2145508f,0.2145508f,0.2145508f,0.2149012f,0.2202076f,0.2293340f,0.2424162f,0.2590739f,0.2783509f,0.2987568f,0.3184912f,0.3358319f,0.3495416f,0.3591139f,0.3647861f,0.3673856f,0.3681233f,0.3683944f,0.3695750f,0.3728131f,0.3788683f,0.3880804f,0.4004677f,0.4158624f,0.4339747f,0.4543560f,0.4763265f,0.4989635f,0.5212133f,0.5421007f,0.5609344f,0.5774130f,0.5916212f,0.6040008f,0.6153743f,0.6270191f,0.6406703f,0.6582477f,0.6811574f,0.7093732f,0.7410138f,0.7730317f,0.8025908f,0.8280354f,0.8489607f,0.8657567f,0.8791311f},{0.0477905f,0.0579290f,0.0652394f,0.0709251f,0.0759303f,0.0810240f,0.0869382f,0.0944296f,0.1042126f,0.1167671f,0.1320842f,0.1494697f,0.1675477f,0.1845381f,0.1987372f,0.2090025f,0.2150438f,0.2174359f,0.2174359f,0.2174359f,0.2174359f,0.2185435f,0.2238704f,0.2330393f,0.2461641f,0.2628277f,0.2820654f,0.3024292f,0.3221980f,0.3397239f,0.3537968f,0.3638704f,0.3700829f,0.3731275f,0.3740808f,0.3742401f,0.3749560f,0.3774407f,0.3825926f,0.3909172f,0.4025695f,0.4174532f,0.4352789f,0.4555430f,0.4774810f,0.5000858f,0.5222469f,0.5429712f,0.5615774f,0.5777786f,0.5916662f,0.6036857f,0.6146822f,0.6259974f,0.6394836f,0.6572063f,0.6806664f,0.7097803f,0.7424451f,0.7753531f,0.8055190f,0.8312808f,0.8523069f,0.8690719f,0.8823476f},{0.0509434f,0.0622075f,0.0705461f,0.0769958f,0.0823926f,0.0874655f,0.0929598f,0.0996759f,0.1083895f,0.1196642f,0.1336139f,0.1497120f,0.1667709f,0.1831673f,0.1972688f,0.2078937f,0.2146156f,0.2178242f,0.2185777f,0.2185777f,0.2187220f,0.2211656f,0.2267895f,0.2362293f,0.2495848f,0.2664139f,0.2857625f,0.3062517f,0.3262685f,0.3442589f,0.3590401f,0.3700032f,0.3771451f,0.3809734f,0.3823780f,0.3825170f,0.3826939f,0.3841931f,0.3880953f,0.3951444f,0.4057146f,0.4198422f,0.4372514f,0.4573429f,0.4791906f,0.5016289f,0.5234575f,0.5436930f,0.5617435f,0.5774417f,0.5909826f,0.6028775f,0.6140014f,0.6257056f,0.6398457f,0.6584739f,0.6830148f,0.7132065f,0.7467159f,0.7800864f,0.8103403f,0.8359308f,0.8566557f,0.8730826f,0.8860329f},{0.0548882f,0.0674653f,0.0769777f,0.0842544f,0.0899927f,0.0948713f,0.0996568f,0.1052113f,0.1123882f,0.1218464f,0.1338316f,0.1480046f,0.1634085f,0.1786428f,0.1922184f,0.2029657f,0.2103361f,0.2145095f,0.2163232f,0.2170835f,0.2183157f,0.2214869f,0.2277476f,0.2377505f,0.2515824f,0.2687874f,0.2884409f,0.3092551f,0.3297434f,0.3484545f,0.3642248f,0.3763582f,0.3846745f,0.3894604f,0.3913971f,0.3914999f,0.3914999f,0.3914999f,0.3938909f,0.3995198f,0.4089244f,0.4222989f,0.4393736f,0.4594026f,0.4812203f,0.5034329f,0.5247269f,0.5441663f,0.5613348f,0.5762916f,0.5894342f,0.6014067f,0.6131287f,0.6259114f,0.6414948f,0.6617422f,0.6878173f,0.7191679f,0.7532595f,0.7866322f,0.8164792f,0.8414715f,0.8615696f,0.8774252f,0.8898875f},{0.0594082f,0.0733764f,0.0840987f,0.0921701f,0.0981281f,0.1025931f,0.1063610f,0.1103735f,0.1155815f,0.1227517f,0.1322680f,0.1439847f,0.1571927f,0.1707491f,0.1833575f,0.1939088f,0.2017643f,0.2069024f,0.2099238f,0.2119389f,0.2143582f,0.2186085f,0.2258345f,0.2366801f,0.2512131f,0.2689762f,0.2890943f,0.3103907f,0.3315196f,0.3511353f,0.3680837f,0.3815564f,0.3911655f,0.3969548f,0.3993975f,0.3993975f,0.3993975f,0.3993975f,0.3993975f,0.4028298f,0.4112208f,0.4240417f,0.4410040f,0.4611677f,0.4830660f,0.5050305f,0.5256310f,0.5440236f,0.5600464f,0.5740742f,0.5867882f,0.5990192f,0.6117420f,0.6261786f,0.6438374f,0.6662275f,0.6940938f,0.7265325f,0.7608851f,0.7938464f,0.8229144f,0.8470356f,0.8663323f,0.8815153f,0.8934353f},{0.0641523f,0.0794469f,0.0912687f,0.0999766f,0.1059468f,0.1097454f,0.1122102f,0.1143810f,0.1173236f,0.1219219f,0.1286952f,0.1376766f,0.1483884f,0.1599398f,0.1712419f,0.1812819f,0.1893760f,0.1953407f,0.1995608f,0.2029430f,0.2067483f,0.2123111f,0.2207191f,0.2325743f,0.2479189f,0.2663070f,0.2869345f,0.3087558f,0.3305791f,0.3511702f,0.3693783f,0.3842639f,0.3952063f,0.4019919f,0.4048983f,0.4048983f,0.4048983f,0.4048983f,0.4048983f,0.4048983f,0.4118611f,0.4244144f,0.4415080f,0.4619743f,0.4840187f,0.5056923f,0.5254730f,0.5426578f,0.5573944f,0.5704258f,0.5827579f,0.5954312f,0.6094689f,0.6259521f,0.6460587f,0.6708188f,0.7004699f,0.7337699f,0.7680537f,0.8003077f,0.8284090f,0.8515827f,0.8700800f,0.8846362f,0.8960780f},{0.0686879f,0.0851120f,0.0977909f,0.1068685f,0.1125816f,0.1154631f,0.1164129f,0.1165870f,0.1171780f,0.1191880f,0.1232542f,0.1295530f,0.1377899f,0.1472825f,0.1571292f,0.1664289f,0.1745005f,0.1810591f,0.1863209f,0.1910060f,0.1962061f,0.2031197f,0.2127317f,0.2255747f,0.2416618f,0.2605729f,0.2815944f,0.3038284f,0.3262517f,0.3477541f,0.3671944f,0.3834965f,0.3957912f,0.4035952f,0.4069973f,0.4069973f,0.4069973f,0.4069973f,0.4069973f,0.4069973f,0.4105235f,0.4230611f,0.4404311f,0.4612275f,0.4833474f,0.5046098f,0.5234596f,0.5393815f,0.5528539f,0.5649860f,0.5770942f,0.5904079f,0.6059664f,0.6246611f,0.6472752f,0.6743067f,0.7054886f,0.7393241f,0.7732660f,0.8046754f,0.8318148f,0.8541445f,0.8719946f,0.8860884f,0.8972085f},{0.0725761f,0.0898472f,0.1030643f,0.1121940f,0.1173725f,0.1191349f,0.1191349f,0.1191349f,0.1191349f,0.1191349f,0.1191349f,0.1203928f,0.1264781f,0.1341296f,0.1425883f,0.1510602f,0.1589042f,0.1657956f,0.1718415f,0.1776073f,0.1840144f,0.1921003f,0.2027206f,0.2163251f,0.2329022f,0.2520707f,0.2732201f,0.2956106f,0.3184001f,0.3406219f,0.3611673f,0.3788391f,0.3925184f,0.4014403f,0.4054947f,0.4054947f,0.4054947f,0.4054947f,0.4054947f,0.4054947f,0.4073610f,0.4200191f,0.4376409f,0.4585967f,0.4805444f,0.5011723f,0.5189824f,0.5336860f,0.5460734f,0.5575597f,0.5696993f,0.5838440f,0.6009976f,0.6218275f,0.6467119f,0.6756480f,0.7079506f,0.7419889f,0.7754251f,0.8060105f,0.8323429f,0.8540507f,0.8714916f,0.8853482f,0.8963480f},{0.0754319f,0.0932336f,0.1066578f,0.1155360f,0.1199518f,0.1204833f,0.1204833f,0.1204833f,0.1204833f,0.1204833f,0.1204833f,0.1204833f,0.1204833f,0.1217094f,0.1290244f,0.1367282f,0.1442388f,0.1512390f,0.1577784f,0.1643054f,0.1715851f,0.1804939f,0.1917554f,0.2057426f,0.2224309f,0.2414877f,0.2624095f,0.2846143f,0.3074467f,0.3301043f,0.3515482f,0.3704985f,0.3856071f,0.3958186f,0.4007959f,0.4011951f,0.4011951f,0.4011951f,0.4011951f,0.4011951f,0.4028991f,0.4156759f,0.4333552f,0.4541234f,0.4755069f,0.4952015f,0.5118702f,0.5254753f,0.5370617f,0.5482457f,0.5607038f,0.5758142f,0.5944887f,0.6171640f,0.6438633f,0.6741881f,0.7071700f,0.7411561f,0.7740528f,0.8039554f,0.8297167f,0.8510654f,0.8683479f,0.8821909f,0.8932648f},{0.0769599f,0.0949786f,0.1083106f,0.1166966f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1202126f,0.1244667f,0.1316380f,0.1385952f,0.1453653f,0.1523117f,0.1600680f,0.1693683f,0.1808246f,0.1947542f,0.2111367f,0.2296955f,0.2500290f,0.2717012f,0.2942375f,0.3170137f,0.3391015f,0.3591945f,0.3757592f,0.3874558f,0.3936834f,0.3949593f,0.3949593f,0.3949593f,0.3949593f,0.3949593f,0.3978338f,0.4106118f,0.4280374f,0.4481754f,0.4685486f,0.4870045f,0.5024592f,0.5151268f,0.5262259f,0.5374480f,0.5504611f,0.5665695f,0.5865486f,0.6106315f,0.6385858f,0.6697631f,0.7030539f,0.7368562f,0.7692969f,0.7987292f,0.8241731f,0.8454039f,0.8627367f,0.8767418f,0.8880392f},{0.0769832f,0.0949247f,0.1079196f,0.1156588f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1182487f,0.1216045f,0.1284393f,0.1352373f,0.1422998f,0.1501553f,0.1594265f,0.1706462f,0.1841064f,0.1998111f,0.2175450f,0.2369976f,0.2578589f,0.2798156f,0.3024213f,0.3248900f,0.3459506f,0.3639480f,0.3772867f,0.3850747f,0.3876222f,0.3876222f,0.3876222f,0.3876222f,0.3876222f,0.3928263f,0.4054115f,0.4222254f,0.4412893f,0.4602493f,0.4772253f,0.4914446f,0.5033486f,0.5142397f,0.5257638f,0.5394633f,0.5564860f,0.5774491f,0.6024380f,0.6310880f,0.6626540f,0.6960035f,0.7296136f,0.7617673f,0.7909718f,0.8163335f,0.8376376f,0.8551652f,0.8694426f,0.8810533f},{0.0754806f,0.0930782f,0.1055510f,0.1125799f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1143263f,0.1208217f,0.1275095f,0.1344537f,0.1421019f,0.1509972f,0.1616295f,0.1742968f,0.1890481f,0.2057338f,0.2241226f,0.2440049f,0.2651994f,0.2874207f,0.3100388f,0.3318703f,0.3512122f,0.3662655f,0.3758439f,0.3799928f,0.3801295f,0.3801295f,0.3801295f,0.3809652f,0.3883690f,0.4005289f,0.4163849f,0.4340015f,0.4512547f,0.4666159f,0.4796401f,0.4909502f,0.5018476f,0.5138347f,0.5282407f,0.5460029f,0.5675828f,0.5929877f,0.6218447f,0.6534464f,0.6867213f,0.7202213f,0.7523033f,0.7815260f,0.8070115f,0.8285318f,0.8463428f,0.8609462f,0.8729087f},{0.0726244f,0.0896504f,0.1014778f,0.1078151f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1088905f,0.1089635f,0.1154936f,0.1219859f,0.1286509f,0.1358738f,0.1441465f,0.1539475f,0.1656090f,0.1792432f,0.1947702f,0.2120264f,0.2308768f,0.2512385f,0.2729570f,0.2955524f,0.3179625f,0.3385046f,0.3552448f,0.3667293f,0.3727039f,0.3743700f,0.3743700f,0.3743700f,0.3774537f,0.3847476f,0.3962427f,0.4108463f,0.4267508f,0.4421389f,0.4558663f,0.4677955f,0.4786733f,0.4897289f,0.5022517f,0.5173033f,0.5355849f,0.5574220f,0.5828148f,0.6114891f,0.6428784f,0.6760275f,0.7095425f,0.7417754f,0.7712461f,0.7970335f,0.8188803f,0.8370292f,0.8519799f,0.8643029f},{0.0687919f,0.0850796f,0.0962039f,0.1019360f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1025701f,0.1057430f,0.1121262f,0.1183760f,0.1246643f,0.1313280f,0.1388292f,0.1476593f,0.1582067f,0.1706608f,0.1850141f,0.2011615f,0.2190202f,0.2385723f,0.2597590f,0.2822290f,0.3050523f,0.3266174f,0.3449279f,0.3583126f,0.3662148f,0.3695662f,0.3704997f,0.3715946f,0.3750484f,0.3820794f,0.3926897f,0.4058225f,0.4198721f,0.4333706f,0.4455515f,0.4565389f,0.4671433f,0.4784663f,0.4915423f,0.5071389f,0.5257182f,0.5474984f,0.5725346f,0.6007321f,0.6317377f,0.6647459f,0.6983967f,0.7309737f,0.7608871f,0.7871255f,0.8093884f,0.8279158f,0.8432254f,0.8559104f},{0.0645168f,0.0799917f,0.0904308f,0.0956969f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0961428f,0.0977362f,0.1042211f,0.1104670f,0.1164546f,0.1223198f,0.1283609f,0.1350252f,0.1428331f,0.1522431f,0.1635304f,0.1767623f,0.1918847f,0.2088497f,0.2276770f,0.2483691f,0.2706729f,0.2937822f,0.3161848f,0.3358835f,0.3510535f,0.3608617f,0.3659422f,0.3682064f,0.3701097f,0.3737817f,0.3803935f,0.3899429f,0.4014795f,0.4136548f,0.4253617f,0.4361755f,0.4464211f,0.4569165f,0.4685961f,0.4822185f,0.4982530f,0.5169350f,0.5384066f,0.5628248f,0.5903281f,0.6208209f,0.6536680f,0.6875304f,0.7205833f,0.7510784f,0.7778789f,0.8006285f,0.8195704f,0.8352540f,0.8483113f}};
    if(!std::isfinite(p) || p<0 || p>1)return p;
    const unsigned cell=mode==1?0:1+sample_bin(seed,index);
    const int bin=std::clamp(int(64*p+.5f),0,64);
    return table[cell][bin];
}
}

namespace bk = basalt::kernels;
// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true, false, -1, true);
    }
    return check(err);
}

// A draft_batch settles its slots one after the other: each slot's MTP rows join one call instead of a call of their own
// (about ten small kernels each). The rows' states are copied now, before the slot's last-state copy overwrites h_last_.
bool Session::history_queue(int64_t pos0, int rows, const int32_t* next, const float* h) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (!q.on || q.rows + rows > q.cap || (int) q.items.size() >= bk::kWindowSegsMax) return false;
    const size_t E = (size_t) g_.n_embd;
    float* dst = b.dr.cat + (size_t) q.rows * E;
    cudaMemcpyAsync(dst, h, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    for (int i = 0; i < rows; ++i) {
        q.tok.push_back(next[i]);
        q.pos.push_back((int32_t) (pos0 + i));
    }
    q.items.push_back({this, q.rows, rows});
    q.rows += rows;
    return true;
}

// The queued slots' MTP cache rows in one pass over every row, each segment's keys to its own session's cache (the rows
// are what mtp_history makes of them alone, row by row).
bool Session::history_flush(std::string& err) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (q.items.empty()) return true;
    const MtpWeights& mt = *m_.mtp();
    Work& w = b.w;
    const int E = g_.n_embd, rows = q.rows;
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, w.R);
    std::fill(io, io + (size_t) kHistoryIoPlanes * w.R, 0);
    std::copy(q.tok.begin(), q.tok.end(), io);
    std::copy(q.pos.begin(), q.pos.end(), io + w.R);
    cudaMemcpyAsync(w.io, io, (size_t) kHistoryIoPlanes * w.R * 4, cudaMemcpyHostToDevice, stream_);
    segs_.clear();
    for (const BatchScratch::History::Item& it : q.items) segs_.push_back({it.s, it.row0, it.rows, (int64_t) q.pos[(size_t) it.row0], 1});
    stage_row_kv(slot, true);   // the MTP block's row table for these rows: each row's own session's cache
    cudaEventRecord(b.stage_ev[slot], stream_);
    try {
        embed_rows(m_.embedding(), w.io, rows, E, w.xr, stream_);
        mtp_concat(w.xr, b.dr.cat, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, stream_);
        mx8(w, mt.eh, w.proj, rows, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, rows, w.io + w.R, true, false, kMtpState);
    } catch (const std::exception& e) {
        segs_.clear();
        err = e.what();
        return false;
    }
    segs_.clear();
    q.items.clear(), q.tok.clear(), q.pos.clear();
    q.rows = 0;
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    const bool ring = m_.experts()->draft_ram_all();
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: with a peer card the route goes first on this
        // stream and the card's own experts run beside the mixer and the shared expert on the side stream (hiding the
        // peer wait), merged after them; on one card there is no peer wait to hide
        const bool fork = m_.experts()->off_card() && m_.experts()->peer();
        if (fork) {
            const int32_t* ids = moe_route(w, mt.moe, w.xr, rows, ring);
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(side_, fork_ev_, 0);
            std::swap(stream_, side_);
            {
                const bk::PdlScope pdl(true, true);
                decode_own(w, mt.moe, rows, ids);
            }
            std::swap(stream_, side_);
            cudaEventRecord(join_ev_, side_);
        }
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        bk::add_rms_norm(b.dr.x, w.upd, nullptr, mt.ffn_norm, rows, E, eps, b.dr.res, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, rows, w.upd);
        if (fork) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            moe_finish(w, mt.moe, rows, ring, w.routed);
        } else {
            moe(w, mt.moe, w.xr, rows, ring, w.routed);
        }
        bk::add_rms_norm(w.routed, w.upd, b.dr.res, mt.norm, rows, E, eps, nullptr, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) {
            // the fused pick cannot run on this device: its three steps unfused, as qwen4exp's slots do
            bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
            bk::row_top_prob(b.logits, rows, (int) head.rows, pick, lp, stream_);
            bk::map_ids(pick, m_.draft_map(), rows, stream_);
            continue;
        }
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (m_.dflash()) return dflash_batch(peers, anchors, pos, n, count);
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    {
        // the slots' settles queue their MTP rows (history_queue); they run as one call once every slot is settled
        struct Collect {
            BatchScratch::History& q;
            Collect(BatchScratch::History& h, int cap) : q(h) {
                q.on = true, q.cap = cap;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
            ~Collect() {
                q.on = false;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
        } collect(b.hist, std::min(kHistoryRows, b.w.R));
        const model::Result r = collect_draft_batch<model::Result>(
            count,
            [&](int i) -> model::Result {
                Session* s = static_cast<Session*>(peers[i]);
                int k = n[i];
                if (model::Result dr = s->draft_ready(pos[i], k); !dr.ok()) return dr;
                if (k == 0) return {};
                if (!m_.draft_ctx(nullptr, 0, anchors[i], stream_))
                    return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
                on.push_back(s), at.push_back(i);
                s->ds_.pending = k;
                most = std::max(most, k);
                return {};
            },
            [&](std::string& herr) {
                b.hist.on = false;
                return history_flush(herr);   // the settled slots' rows, also when a later slot failed
            },
            [&] {
                for (Session* s : on) s->ds_.pending = 0;
                on.clear(), at.clear();
            },
            [](const std::string& herr) {
                return model::Result{model::Status::Error, "mistral5: the drafter: " + herr};
            });
        if (!r.ok()) return r;
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_draft(stream_, err)) return fail(err);
    try {
        const bk::PdlScope pdl(true, true);
        m_.bump_batch_round_gen();
        draft_rows(rows, most, most_keys);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys, int first) {
    // The session owns both buffers and pins the host buffer. Positions and
    // the anchor change in the input buffer. Only the keyed width affects sizes.
    if (!first) cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const bool all_steps = m_.experts()->draft_ram_all();
    for (int j = first; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? h_last_ : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_pair(ds_.x, mt.moe.norm, mt.attn_norm, E, eps, w.xr, w.xa, stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        const bool ring = all_steps || (j == 0 && m_.experts()->draft_ram_step0());
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        const bool overlap = !ring && !m_.experts()->peer() && m_.slots() == 1;
        {
            struct SwapStreams {
                cudaStream_t &a, &b;
                ~SwapStreams() { std::swap(a, b); }
            } restore{stream_, side_};
            std::swap(stream_, side_);
            const bk::PdlScope pdl(true, true);
            moe_start(w, mt.moe, w.xr, 1, ring);
            // The latent sum and output projection depend only on the routed branch.
            if (overlap) moe_finish(w, mt.moe, 1, false, w.routed);
        }
        cudaEventRecord(join_ev_, side_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        bk::rms_norm_sum(ds_.x, w.upd, nullptr, mt.ffn_norm, E, eps, ds_.res, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        bk::pdl_state().plain = 1;  // the first consumer must wait on both branches
        if (!overlap) moe_finish(w, mt.moe, 1, ring, w.routed);
        bk::rms_norm_sum(w.routed, w.upd, ds_.res, mt.norm, E, eps, nullptr, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + j;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        auto* lists = reinterpret_cast<bk::MxScreenRows*>(ds_.io + Drafts::kLists);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_, ds_.collect ? lists + j : nullptr);
    }
    const size_t bytes = ds_.collect ? 2 * kMaxDrafts * 4 + n * sizeof(bk::MxScreenRows) : (kMaxDrafts + n) * 4;
    cudaMemcpyAsync(ds_.io_h + Drafts::kPicks, ds_.io + Drafts::kPicks, bytes,
                    cudaMemcpyDeviceToHost, stream_);
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    const auto previous = ds_.cached_anchor;
    ds_.cached_anchor.clear();
    ds_.offered = 0;
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err, /*defer_peer=*/true)) return {model::Status::Error, "mistral5: " + err};
    const bool hit = kAnchorTrial && previous.stage == Drafts::Anchor::Stage::Verified &&
                     shared_lookup() && m_.batch().lookup_owner == this && !m_.batch().hist.on &&
                     previous.batch_generation == m_.batch_round_gen() && !stale_ && !shared_end_ &&
                     segs_.empty() && win_rows_ >= 2 && win_rows_ <= kMaxDrafts + 1 &&
                     win_tok_.size() == (size_t) win_rows_ && previous.matches(win_pos_, win_tok_.data(), win_rows_) &&
                     pos == win_pos_ + 1 && mtp_next_ == win_pos_ - 1 && backed_ >= pos;
    AnchorBytes before{};
    if (kAnchorTrial == 1 && hit && !read_anchor(mtp_cache_, mtp_next_, stream_, before))
        return {model::Status::Error, "mistral5: cannot snapshot draft anchor"};
    if (stale_ || !settle(pos, err, kAnchorTrial == 2 && hit) || mtp_next_ != pos - 1) {
        n = 0;
        return {};
    }
    if (kAnchorTrial == 1 && hit) {
        AnchorBytes after{};
        if (!read_anchor(mtp_cache_, previous.pos - 1, stream_, after) || before != after) {
            stale_ = true;
            return {model::Status::Error, "mistral5: draft anchor audit failed"};
        }
    }
    if (hit) {
        static thread_local uint64_t hits = 0;
        if (++hits == 1 || hits % 128 == 0)
            basalt::log::info("basalt mistral5", "anchor trial %d hits %llu", kAnchorTrial, (unsigned long long) hits);
    }
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.tp2()) return draft_begin_tp2(anchor, pos, n);
    if (m_.dflash()) return dflash_begin(anchor, pos, n);
    const bool probe = std::exchange(ds_.probe, false);
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    basalt::spec::ns_prob_n=0;
    pending_offset=-1;
    const auto& sample=sampling_;
    if(confidence_trial() && m_.slots()==1 && m_.draft_map() && ns_last_draw_position>=0 &&
       pos>ns_last_draw_position && !sample.greedy && !sample.draw_drafts && sample.temperature==.6f &&
       sample.top_p==.95f && sample.top_k==20 && sample.n_drawn==0 &&
       !sample.row_seeds && !sample.row_counters)
        pending_offset=sample.counter+uint64_t(pos-ns_last_draw_position);
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    if (!m_.draft_ctx(nullptr, 0, anchor, stream_))
        return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
    if (!m_.experts()->begin_draft(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    const bool split = probe && n >= 2 && n <= 3 && m_.slots() == 1 && m_.batch_rows() == 0 &&
                       m_.draft_map() && !m_.experts()->peer();
    if (model::Result r = draft_pass(0, split ? 1 : n, keys); !r.ok()) return r;
    ds_.continuation_keys = split ? keys : 0;
    if (!m_.experts()->prepare_target(stream_, err)) {
        (void) cudaStreamSynchronize(stream_);
        return {model::Status::Error, "mistral5: the drafter: " + err};
    }
    ds_.pending = n;
    // draft_batch stages its positions elsewhere. Only this call used the session's own anchor.
    if (kAnchorTrial && shared_lookup() && m_.batch().lookup_owner == this && !split && !ds_.collect &&
        !m_.adapters() && !m_.kv_host_vmm() && !shared_end_ && !m_.flags().reproducible &&
        m_.experts()->peer() && m_.kv_fmt() == KvFmt::Int8 && m_.draft_map() && g_.n_embd == 3072 &&
        g_.head_dim == kSdsaHeadDim && g_.idx_heads == 4 && g_.idx_dim == kIdxDim && g_.top_k == 2048 &&
        keys <= g_.top_k && mtp_cache_.fmt == KvFmt::Bf16 && mtp_cache_.kv && mtp_cache_.idx)
        ds_.cached_anchor = {pos, anchor, Drafts::Anchor::Stage::InFlight, n, m_.batch_round_gen()};
    return {};
}

// The first pick and optional suffix reuse the same DS scratch. Their
// graph keys include the original key bound, end step and entry step.
// No new position, anchor, cache settlement or tier advance for a suffix.
model::Result Session::draft_pass(int first, int n, int64_t keys) {
    std::string err;
    // A failed operation must not leave the previous result visible to draft_end.
    const auto cancel = [&](const std::string& reason) -> model::Result {
        ds_.pending = 0;
        const cudaError_t drained = cudaStreamSynchronize(stream_);
        if (drained != cudaSuccess)
            return {model::Status::Error, "mistral5: cannot finish draft stream: " + std::string(cudaGetErrorString(drained))};
        return {model::Status::Error, "mistral5: draft failed: " + reason};
    };
    static_assert(kMaxDrafts < 16);
    const TierExperts& ex = *m_.experts();
    const bool ram = first == 0 && ex.draft_ram_step0();
    const uint64_t key = draft_graph_key(keys, ds_.collect, first, n, ram, ex.off_card(), ex.draft_ram_all());
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return cancel(err);
        } else if (ds_.direct.insert(key).second || ds_nocapture_.count(key) != 0) {
            draft_chain(n, keys, first);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return cancel("graph eviction");
                evict_graphs(keys);
            }
            core::CapturedGraph gr;
            ns_hint::Guard l2(m_.head_screen(),bk::mx_screen_bytes(3072,m_.draft_head().rows),n);
            const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_chain(n, keys, first); },
                                                                 [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
            if (ran == core::CaptureRun::Failed) return cancel(err);
            if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(key, std::move(gr));
            else ds_nocapture_.insert(key);
        }
    } catch (const std::exception& e) {
        return cancel(e.what());
    }
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (m_.dflash()) return dflash_end(ids, conf, max_n, n);
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    const int pending = ds_.pending;
    const auto launched = ds_.cached_anchor;
    ds_.cached_anchor.clear();
    ds_.pending = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(pending, max_n);
    const int64_t keys = std::exchange(ds_.continuation_keys, int64_t{0});
    if (keys && n > 1) {
        // This path has a subset map. lp_h[0] is a probability. Stop the
        // proposal chain, never the target draw or its acceptance test.
        const float p = ds_.lp_h[0];
        if ((p >= 0.f && p < 0.5f) || (need && !need(&p, 0, n))) {
            n = 1;
        } else {
            // Preserve the first pass's key bound and position staging. Later
            // proposals cost a complete draft step even when never verified.
            for (int step = 1; step < n; ++step) {
                if (model::Result r = draft_pass(step, step + 1, keys); !r.ok()) return r;
                if (cudaStreamSynchronize(stream_) != cudaSuccess)
                    return {model::Status::Error, "mistral5: the draft continuation failed"};
                if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: " + err};
                if (step == 1 && n == 3 && p * ds_.lp_h[1] < 0.60f) n = 2;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[i];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    ds_.offered = ds_.collect ? n : 0;
    // In a solo chain the D2H tail starts after the pinned positions and
    // anchor. Publish only after every pass has synchronized successfully.
    if (n > 0 && m_.slots() == 1 && !m_.batch_rows() && !m_.experts()->peer() && g_.n_embd == 3072)
        ds_.cached_anchor = {int64_t(ds_.io_h[0]) + 1, ds_.io_h[kMaxDrafts]};
    else if (launched.stage == Drafts::Anchor::Stage::InFlight && n > 0 && n == launched.steps &&
             launched.pos == int64_t(ds_.io_h[0]) + 1 && launched.token == ds_.io_h[kMaxDrafts]) {
        ds_.cached_anchor = launched;
        ds_.cached_anchor.stage = Drafts::Anchor::Stage::Ready;
    }
    ds_.pending = 0;
    if(pending_offset>=0 && conf && confidence_trial()){
        const uint64_t seed=sampling_.seed;
        static thread_local int trials=0;
        if(++trials<4 || pending_offset==1)
            std::fprintf(stderr,"NS_CALIB applied offset=%lld bin=%u\n",(long long)pending_offset,sample_bin(seed,pending_offset));
        // Save a separate estimate. Every other policy input keeps its original value.
        if(n>0 && n<=3) {
            for(int i=0;i<n;++i) {
                basalt::spec::ns_orig[i]=conf[i];
                basalt::spec::ns_prob[i]=calibrate(conf[i],2,seed,pending_offset+i);
            }
            basalt::spec::ns_prob_n=n;
            basalt::spec::ns_prob_mode=confidence_trial();
        }
        pending_offset=-1;
    }
    return {};
}

}  // namespace basalt::models::mistral5
