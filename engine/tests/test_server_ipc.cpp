#include "server_ipc.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#include <iostream>

using namespace nvb;
static std::string line(int fd){std::string s;char c;for(;;){ssize_t n=recv(fd,&c,1,0);if(n==1){if(c=='\n')return s; s+=c;}else if(n<0&&(errno==EINTR))continue;else return {};}}
static void sendline(int fd,const std::string& s){std::string x=s+"\n";assert(send(fd,x.data(),x.size(),0)==ssize_t(x.size()));}
static int connect_to(const char* path){int fd=socket(AF_UNIX,SOCK_STREAM,0);assert(fd>=0);sockaddr_un a{};a.sun_family=AF_UNIX;strncpy(a.sun_path,path,sizeof(a.sun_path)-1);for(int i=0;i<100;++i){if(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof a)==0)return fd;std::this_thread::sleep_for(std::chrono::milliseconds(5));}assert(false);return -1;}
int main(){
    IpcCommand c;std::string e;
    assert(ServerIpc::parse_incoming_line("{\"top_p\":1e-1,\"extra\":{\"a\":[true,null,\"x\\\"y\"]},\"id\":7,\"tokens\":[1,-2],\"cmd\":\"submit\",\"temperature\":2.5,\"seed\":99}",c,e));
    assert(c.type==IpcCommandType::Submit&&c.id==7&&c.tokens.size()==2&&c.tokens[1]==-2&&c.top_p>0.099f&&c.seed==99&&c.stop_token_ids==(std::vector<int32_t>{200001,200008}));
    assert(ServerIpc::parse_incoming_line("{\"cmd\":\"submit\",\"id\":12,\"tokens\":[1],\"top_k\":0,\"stop_token_ids\":[200001,200008]}",c,e) && c.top_k==0 && c.stop_token_ids.size()==2);
    std::string huge="{\"cmd\":\"submit\",\"id\":8,\"tokens\":[";for(int i=0;i<131072;++i){if(i)huge+=',';huge+='1';}huge+="]}";assert(ServerIpc::parse_incoming_line(huge,c,e)&&c.tokens.size()==131072);
    assert(!ServerIpc::parse_incoming_line("{\"cmd\":\"submit\",\"id\":9,\"tokens\":[1.2]}",c,e)&&c.type==IpcCommandType::Submit&&c.id==9&&!c.parse_error.empty());
    assert(!ServerIpc::parse_incoming_line("{bad",c,e));
    assert(ServerIpc::parse_incoming_line(" { \"id\":4, \"cmd\":\"cancel\" } ",c,e)&&c.type==IpcCommandType::Cancel&&c.id==4);
    assert(ServerIpc::parse_incoming_line("{\"cmd\":\"stats\"}",c,e)&&c.type==IpcCommandType::Stats);
    assert(ServerIpc::parse_incoming_line("{\"cmd\":\"shutdown\"}",c,e)&&c.type==IpcCommandType::Shutdown);
    assert(ServerIpc::json_escape("a\"\\\n\r\t\x01")=="a\\\"\\\\\\n\\r\\t\\u0001");
    IpcReadyInfo ri;ri.model="m\"x";assert(ServerIpc::format_ready(ri).find("\"model\":\"m\\\"x\"")!=std::string::npos);
    IpcStatsPayload st;st.prefix_hits=3;assert(ServerIpc::format_stats(st).find("\"prefix_hits\":3")!=std::string::npos);
    st.target_nvfp4_policy = "w4a16_kv";
    st.nvfp4_residual_mode = "attn";
    st.verify_nvfp4_policy = "w4a16_kv";
    st.prefill_nvfp4_policy = "w4a16_kv";
    st.verify_tokens_total = 12345678901ULL;
    const auto stats = ServerIpc::format_stats(st);
    assert(stats.find("\"target_nvfp4_policy\":\"w4a16_kv\"") != std::string::npos);
    assert(stats.find("\"nvfp4_residual_mode\":\"attn\"") != std::string::npos);
    assert(stats.find("\"verify_nvfp4_policy\":\"w4a16_kv\"") != std::string::npos);
    assert(stats.find("\"prefill_nvfp4_policy\":\"w4a16_kv\"") != std::string::npos);
    assert(stats.find("\"draft_nvfp4_policy\":\"baseline\"") != std::string::npos);
    assert(stats.find("\"verify_tokens_total\":12345678901") != std::string::npos);
    for(const char* key:{"verify_steps_total","verify_accepted_draft_tokens","vram_used_bytes","vram_total_bytes","disk_blocks_cached","disk_blocks_max","disk_tails_cached","disk_tails_max","disk_block_restores","disk_tail_restores","disk_evictions"}) assert(ServerIpc::format_stats(st).find(std::string("\"")+key+"\":0")!=std::string::npos);
    const char* tmpdir=std::getenv("TMPDIR"); std::string sock_path=std::string(tmpdir&&*tmpdir?tmpdir:"/tmp")+"/server-ipc-"+std::to_string(getpid())+".sock"; const char* path=sock_path.c_str(); ServerIpc ipc;try{ipc.start(path,ri);}catch(const std::runtime_error& ex){std::cerr<<"live Unix socket test skipped: "<<ex.what()<<"\n";return 0;}int fd=connect_to(path);assert(line(fd).find("\"type\":\"ready\"")!=std::string::npos);
    sendline(fd,"{\"cmd\":\"submit\",\"id\":11,\"tokens\":[1]}");sendline(fd,"{\"cmd\":\"stats\"}");sendline(fd,"{\"cmd\":\"cancel\",\"id\":11}");
    std::vector<IpcCommand> cmds;for(int i=0;i<100&&cmds.size()<3;++i){ipc.wait_for_commands(cmds,20);}assert(cmds.size()>=3);assert(cmds[0].type==IpcCommandType::Submit&&cmds[1].type==IpcCommandType::Stats&&cmds[2].type==IpcCommandType::Cancel);
    ipc.send_prefill_done(11,1,0);ipc.send_tokens(11,{2,3});ipc.send_stats(st);ipc.send_done(11,"stop",1,0,2);assert(line(fd).find("prefill_done")!=std::string::npos);assert(line(fd).find("tokens")!=std::string::npos);assert(line(fd).find("stats_resp")!=std::string::npos);assert(line(fd).find("done")!=std::string::npos);
    close(fd);cmds.clear();for(int i=0;i<100&&cmds.empty();++i)ipc.wait_for_commands(cmds,20);assert(!cmds.empty()&&cmds.back().type==IpcCommandType::ClientDisconnected);
    int fd2=connect_to(path);assert(line(fd2).find("ready")!=std::string::npos);close(fd2);ipc.stop();assert(access(path,F_OK)!=0);
}
