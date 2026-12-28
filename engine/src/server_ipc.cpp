#include "server_ipc.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cfloat>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace nvb {
namespace {
struct Parser {
    const std::string& s; size_t p=0;
    void ws(){ while(p<s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\r'||s[p]=='\n')) ++p; }
    bool ch(char c){ ws(); if(p>=s.size()||s[p]!=c)return false; ++p; return true; }
    bool string(std::string& out){
        ws(); if(p>=s.size()||s[p++]!='"')return false; out.clear();
        while(p<s.size()) { unsigned char c=s[p++]; if(c=='"')return true; if(c<0x20)return false;
            if(c!='\\'){out.push_back(char(c));continue;} if(p>=s.size())return false;
            char e=s[p++]; switch(e){case '"':out+='"';break;case '\\':out+='\\';break;case '/':out+='/';break;case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;case 'u': { if(p+4>s.size())return false; unsigned v=0; for(int i=0;i<4;++i){char h=s[p++]; int n=h>='0'&&h<='9'?h-'0':h>='a'&&h<='f'?h-'a'+10:h>='A'&&h<='F'?h-'A'+10:-1; if(n<0)return false;v=(v<<4)|unsigned(n);} if(v<128)out+=char(v);else if(v<2048){out+=char(0xc0|(v>>6));out+=char(0x80|(v&63));}else{out+=char(0xe0|(v>>12));out+=char(0x80|((v>>6)&63));out+=char(0x80|(v&63));} break;} default:return false; }
        } return false;
    }
    bool number(std::string& t){ ws(); size_t b=p; if(p<s.size()&&s[p]=='-')++p; if(p==s.size())return false; if(s[p]=='0')++p; else {if(s[p]<'1'||s[p]>'9')return false;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;} if(p<s.size()&&s[p]=='.'){++p;size_t q=p;while(p<s.size()&&isdigit((unsigned char)s[p]))++p;if(p==q)return false;} if(p<s.size()&&(s[p]=='e'||s[p]=='E')){++p;if(p<s.size()&&(s[p]=='+'||s[p]=='-'))++p;size_t q=p;while(p<s.size()&&isdigit((unsigned char)s[p]))++p;if(p==q)return false;} t=s.substr(b,p-b);return true; }
    bool skip(){ ws(); if(p>=s.size())return false; if(s[p]=='"'){std::string x;return string(x);} if(s[p]=='{'){++p;ws();if(ch('}'))return true;for(;;){std::string k;if(!string(k)||!ch(':')||!skip())return false;if(ch('}'))return true;if(!ch(','))return false;}} if(s[p]=='['){++p;ws();if(ch(']'))return true;for(;;){if(!skip())return false;if(ch(']'))return true;if(!ch(','))return false;}} if(s.compare(p,4,"true")==0){p+=4;return true;}if(s.compare(p,5,"false")==0){p+=5;return true;}if(s.compare(p,4,"null")==0){p+=4;return true;}std::string n;return number(n); }
    bool int64(uint64_t& v){std::string n;if(!number(n)||n.empty()||n[0]=='-'||n.find_first_of(".eE")!=n.npos)return false;auto r=std::from_chars(n.data(),n.data()+n.size(),v);return r.ec==std::errc()&&r.ptr==n.data()+n.size();}
    bool sint(int32_t& v){std::string n;if(!number(n)||n.find_first_of(".eE")!=n.npos)return false;int64_t x;auto r=std::from_chars(n.data(),n.data()+n.size(),x);if(r.ec!=std::errc()||r.ptr!=n.data()+n.size()||x<INT32_MIN||x>INT32_MAX)return false;v=int32_t(x);return true;}
    bool array(std::vector<int32_t>& a){if(!ch('['))return false;a.clear();if(ch(']'))return true;for(;;){int32_t v;if(!sint(v))return false;a.push_back(v);if(ch(']'))return true;if(!ch(','))return false;}}
};
}

std::string ServerIpc::json_escape(const std::string& s){std::string o;for(unsigned char c:s){switch(c){case '"':o+="\\\"";break;case '\\':o+="\\\\";break;case '\n':o+="\\n";break;case '\r':o+="\\r";break;case '\t':o+="\\t";break;default:if(c<32){char b[7];snprintf(b,sizeof b,"\\u%04x",c);o+=b;}else o+=char(c);}}return o;}
bool ServerIpc::parse_incoming_line(const std::string& line,IpcCommand& out,std::string& err){
    out=IpcCommand{}; err.clear(); Parser j{line}; if(!j.ch('{')){err="expected object";return false;} std::string type; bool hasid=false, hastokens=false, bad=false; uint64_t id=0;
    if(!j.ch('}'))for(;;){std::string key;if(!j.string(key)||!j.ch(':')){err="malformed object";return false;} size_t valstart=j.p;
        if(key=="cmd"){if(!j.string(type)){bad=true;err="type must be a string";j.p=valstart;if(!j.skip())return false;}}
        else if(key=="id"){if(!j.int64(id)){bad=true;err="id must be a uint64";j.p=valstart;if(!j.skip())return false;}else hasid=true;}
        else if(key=="tokens"){hastokens=true;if(!j.array(out.tokens)){bad=true;err="tokens must be an int32 array";j.p=valstart;if(!j.skip())return false;}}
        else if(key=="stop_token_ids"){if(!j.array(out.stop_token_ids)){bad=true;err="stop_token_ids must be an int32 array";j.p=valstart;if(!j.skip())return false;}}
        else if(key=="top_k"){int32_t v;if(!j.sint(v)){bad=true;err="top_k must be an integer";j.p=valstart;if(!j.skip())return false;}else out.top_k=v;}
        else if(key=="max_tokens"){int32_t v;if(!j.sint(v)){bad=true;err="max_tokens must be an integer";j.p=valstart;if(!j.skip())return false;}else out.max_tokens=v;}
        else if(key=="temperature"||key=="top_p"){std::string n;if(!j.number(n)){bad=true;err=key+" must be a number";j.p=valstart;if(!j.skip())return false;}else{char* end=nullptr;double v=strtod(n.c_str(),&end);if(!end||*end||!std::isfinite(v)||fabs(v)>FLT_MAX){bad=true;err=key+" is out of range";}else if(key=="temperature")out.temperature=float(v);else out.top_p=float(v);}}
        else if(key=="seed"){uint64_t v;if(!j.int64(v)){bad=true;err="seed must be a uint64";j.p=valstart;if(!j.skip())return false;}else out.seed=v;}
        else if(!j.skip()){err="invalid JSON value";return false;}
        if(j.ch('}')) break;
        if(!j.ch(',')){err="expected comma";return false;}
    }
    j.ws();if(j.p!=line.size()){err="trailing data";return false;} if(type=="submit"){out.type=IpcCommandType::Submit;out.id=id;if(!hasid){bad=true;err="submit requires uint64 id";} if(!hastokens){bad=true;err="submit requires tokens array";} if(bad)out.parse_error=err;return !bad;}
    if(bad) return false;
    if(type=="cancel"&&hasid){out.type=IpcCommandType::Cancel;out.id=id;return true;} if(type=="stats"){out.type=IpcCommandType::Stats;return true;} if(type=="shutdown"){out.type=IpcCommandType::Shutdown;return true;}err="unknown or invalid message type";return false;
}
std::string ServerIpc::format_ready(const IpcReadyInfo& x){return "{\"type\":\"ready\",\"model\":\""+json_escape(x.model)+"\",\"max_batch\":"+std::to_string(x.max_batch)+",\"max_context\":"+std::to_string(x.max_context)+",\"gpu_kv_blocks\":"+std::to_string(x.gpu_kv_blocks)+",\"gpu_kv_tokens\":"+std::to_string(x.gpu_kv_tokens)+",\"cpu_kv_blocks\":"+std::to_string(x.cpu_kv_blocks)+",\"block_size\":"+std::to_string(x.block_size)+"}\n";}
std::string ServerIpc::format_stats(const IpcStatsPayload& s){return "{\"type\":\"stats_resp\",\"active_decode\":"+std::to_string(s.active_decode)+",\"active_prefill\":"+std::to_string(s.active_prefill)+",\"waiting\":"+std::to_string(s.waiting)+",\"gpu_blocks_active\":"+std::to_string(s.gpu_blocks_active)+",\"gpu_blocks_cached\":"+std::to_string(s.gpu_blocks_cached)+",\"gpu_blocks_free\":"+std::to_string(s.gpu_blocks_free)+",\"gpu_blocks_total\":"+std::to_string(s.gpu_blocks_total)+",\"cpu_blocks_cached\":"+std::to_string(s.cpu_blocks_cached)+",\"cpu_blocks_max\":"+std::to_string(s.cpu_blocks_max)+",\"cpu_tails_cached\":"+std::to_string(s.cpu_tails_cached)+",\"cpu_tails_max\":"+std::to_string(s.cpu_tails_max)+",\"disk_blocks_cached\":"+std::to_string(s.disk_blocks_cached)+",\"disk_blocks_max\":"+std::to_string(s.disk_blocks_max)+",\"disk_tails_cached\":"+std::to_string(s.disk_tails_cached)+",\"disk_tails_max\":"+std::to_string(s.disk_tails_max)+",\"disk_block_restores\":"+std::to_string(s.disk_block_restores)+",\"disk_tail_restores\":"+std::to_string(s.disk_tail_restores)+",\"disk_evictions\":"+std::to_string(s.disk_evictions)+",\"prefix_hits\":"+std::to_string(s.prefix_hits)+",\"prefix_misses\":"+std::to_string(s.prefix_misses)+",\"cpu_block_restores\":"+std::to_string(s.cpu_block_restores)+",\"cpu_tail_restores\":"+std::to_string(s.cpu_tail_restores)+",\"cached_tokens_total\":"+std::to_string(s.cached_tokens_total)+",\"prompt_tokens_total\":"+std::to_string(s.prompt_tokens_total)+",\"gen_tokens_total\":"+std::to_string(s.gen_tokens_total)+",\"mean_accept_len\":"+std::to_string(s.mean_accept_len)+
    ",\"verify_steps_total\":"+std::to_string(s.verify_steps_total)+
    ",\"verify_tokens_total\":"+std::to_string(s.verify_tokens_total)+
    ",\"verify_accepted_draft_tokens\":"+std::to_string(s.verify_accepted_draft_tokens)+
    ",\"vram_used_bytes\":"+std::to_string(s.vram_used_bytes)+
    ",\"vram_total_bytes\":"+std::to_string(s.vram_total_bytes)+
    ",\"target_nvfp4_policy\":\""+json_escape(s.target_nvfp4_policy)+"\""+
    ",\"nvfp4_residual_mode\":\""+json_escape(s.nvfp4_residual_mode)+"\""+
    ",\"verify_nvfp4_policy\":\""+json_escape(s.verify_nvfp4_policy)+"\""+
    ",\"prefill_nvfp4_policy\":\""+json_escape(s.prefill_nvfp4_policy)+"\""+
    ",\"draft_nvfp4_policy\":\""+json_escape(s.draft_nvfp4_policy)+"\""+
    ",\"prefill_fwd_s\":"+std::to_string(s.prefill_fwd_s)+",\"prefill_ingest_s\":"+std::to_string(s.prefill_ingest_s)+",\"prefill_fwd_tokens\":"+std::to_string(s.prefill_fwd_tokens)+",\"prefill_fwd_calls\":"+std::to_string(s.prefill_fwd_calls)+",\"draft_s\":"+std::to_string(s.draft_s)+",\"verify_fwd_s\":"+std::to_string(s.verify_fwd_s)+",\"verify_post_s\":"+std::to_string(s.verify_post_s)+",\"verify_steps\":"+std::to_string(s.verify_steps)+",\"verify_rows\":"+std::to_string(s.verify_rows)+",\"plain_dec_s\":"+std::to_string(s.plain_dec_s)+",\"plain_dec_steps\":"+std::to_string(s.plain_dec_steps)+",\"tail_alloc_s\":"+std::to_string(s.tail_alloc_s)+",\"tail_free_s\":"+std::to_string(s.tail_free_s)+",\"tail_d2h_s\":"+std::to_string(s.tail_d2h_s)+",\"tail_h2d_s\":"+std::to_string(s.tail_h2d_s)+",\"tail_d2h_calls\":"+std::to_string(s.tail_d2h_calls)+",\"tail_h2d_calls\":"+std::to_string(s.tail_h2d_calls)+",\"cublas_tune_s\":"+std::to_string(s.cublas_tune_s)+",\"cublas_tune_calls\":"+std::to_string(s.cublas_tune_calls)+",\"idle_s\":"+std::to_string(s.idle_s)+",\"active_span_s\":"+std::to_string(s.active_span_s)+"}\n";}

ServerIpc::ServerIpc()=default;
ServerIpc::~ServerIpc(){stop();}
void ServerIpc::start(const std::string& path,const IpcReadyInfo& info){
    if(running_) throw std::runtime_error("IPC already running");
    if(path.size()>=sizeof(sockaddr_un::sun_path)) throw std::runtime_error("Unix socket path too long");
    ::signal(SIGPIPE,SIG_IGN);socket_path_=path;ready_info_=info;::unlink(path.c_str());listen_fd_=::socket(AF_UNIX,SOCK_STREAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);if(listen_fd_<0)throw std::runtime_error("socket: "+std::string(strerror(errno)));
    sockaddr_un addr{};addr.sun_family=AF_UNIX;std::memcpy(addr.sun_path,path.c_str(),path.size()+1);
    if(::bind(listen_fd_,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0){int e=errno;::close(listen_fd_);listen_fd_=-1;throw std::runtime_error("bind: "+std::string(strerror(e)));}
    if(::listen(listen_fd_,8)<0){int e=errno;::close(listen_fd_);listen_fd_=-1;::unlink(path.c_str());throw std::runtime_error("listen: "+std::string(strerror(e)));}
    if(::pipe2(wake_pipe_,O_NONBLOCK|O_CLOEXEC)<0){int e=errno;::close(listen_fd_);listen_fd_=-1;::unlink(path.c_str());throw std::runtime_error("pipe2: "+std::string(strerror(e)));}
    running_=true;io_thread_=std::thread(&ServerIpc::io_loop,this);
}
void ServerIpc::stop(){if(!running_.exchange(false)){if(io_thread_.joinable())io_thread_.join();return;}wake_io();in_cv_.notify_all();if(io_thread_.joinable())io_thread_.join();if(listen_fd_>=0){::close(listen_fd_);listen_fd_=-1;}for(int& fd:wake_pipe_)if(fd>=0){::close(fd);fd=-1;}if(!socket_path_.empty())::unlink(socket_path_.c_str());}
void ServerIpc::wake_io(){if(wake_pipe_[1]>=0){char c=1;ssize_t ignored=::write(wake_pipe_[1],&c,1);(void)ignored;}}
void ServerIpc::push_command(IpcCommand c){{std::lock_guard<std::mutex> l(in_mu_);inbox_.push_back(std::move(c));}in_cv_.notify_one();}
void ServerIpc::drain_commands(std::vector<IpcCommand>& out){std::lock_guard<std::mutex> l(in_mu_);while(!inbox_.empty()){out.push_back(std::move(inbox_.front()));inbox_.pop_front();}}
void ServerIpc::wait_for_commands(std::vector<IpcCommand>& out,int ms){std::unique_lock<std::mutex> l(in_mu_);in_cv_.wait_for(l,std::chrono::milliseconds(ms),[&]{return !inbox_.empty()||!running_;});while(!inbox_.empty()){out.push_back(std::move(inbox_.front()));inbox_.pop_front();}}
void ServerIpc::enqueue_outgoing(std::string s){{std::lock_guard<std::mutex> l(out_mu_);outbox_.push_back(std::move(s));}wake_io();}
void ServerIpc::send_prefill_done(uint64_t id,int p,int c,double rate){std::string s="{\"type\":\"prefill_done\",\"id\":"+std::to_string(id)+",\"prompt_tokens\":"+std::to_string(p)+",\"cached_tokens\":"+std::to_string(c);if(std::isfinite(rate)&&rate>0.0)s+=",\"prefill_tok_s\":"+std::to_string(rate);enqueue_outgoing(s+"}\n");}
void ServerIpc::send_tokens(uint64_t id,const std::vector<int32_t>& t){std::string s="{\"type\":\"tokens\",\"id\":"+std::to_string(id)+",\"tokens\":[";for(size_t i=0;i<t.size();++i){if(i)s+=',';s+=std::to_string(t[i]);}enqueue_outgoing(s+"]}\n");}
void ServerIpc::send_done(uint64_t id,const std::string& reason,int p,int c,int n,double rate){std::string s="{\"type\":\"done\",\"id\":"+std::to_string(id)+",\"finish_reason\":\""+json_escape(reason)+"\",\"prompt_tokens\":"+std::to_string(p)+",\"cached_tokens\":"+std::to_string(c)+",\"completion_tokens\":"+std::to_string(n);if(std::isfinite(rate)&&rate>0.0)s+=",\"decode_tok_s\":"+std::to_string(rate);enqueue_outgoing(s+"}\n");}
void ServerIpc::send_error(uint64_t id,const std::string& msg){enqueue_outgoing("{\"type\":\"error\",\"id\":"+std::to_string(id)+",\"message\":\""+json_escape(msg)+"\"}\n");}
void ServerIpc::send_stats(const IpcStatsPayload& s){enqueue_outgoing(format_stats(s));}
void ServerIpc::io_loop(){
    int client=-1;std::string read_buf,write_buf;size_t write_pos=0;
    auto disconnect=[&]{if(client>=0){::close(client);client=-1;read_buf.clear();write_buf.clear();write_pos=0;{std::lock_guard<std::mutex> l(out_mu_);outbox_.clear();}IpcCommand c;c.type=IpcCommandType::ClientDisconnected;push_command(std::move(c));}};
    while(running_){short events=POLLIN;{std::lock_guard<std::mutex> l(out_mu_);if(!outbox_.empty()||write_pos<write_buf.size())events|=POLLOUT;}
        pollfd fds[3]{{wake_pipe_[0],POLLIN,0},{listen_fd_,POLLIN,0},{client,short(POLLIN|events),0}};int n=::poll(fds,3,500);if(n<0){if(errno==EINTR)continue;break;}if(!running_)break;
        if(fds[0].revents&POLLIN){char b[128];while(::read(wake_pipe_[0],b,sizeof b)>0){}}
        if(fds[1].revents&POLLIN){int next=::accept4(listen_fd_,nullptr,nullptr,SOCK_NONBLOCK|SOCK_CLOEXEC);if(next>=0){if(client>=0)disconnect();client=next;read_buf.clear();write_buf.clear();write_pos=0;{std::lock_guard<std::mutex> l(out_mu_);outbox_.clear();outbox_.push_back(format_ready(ready_info_));}}}
        if(client>=0&&(fds[2].revents&(POLLERR|POLLHUP|POLLNVAL))){disconnect();continue;}
        if(client>=0&&(fds[2].revents&POLLIN)){char b[65536];for(;;){ssize_t r=::recv(client,b,sizeof b,0);if(r>0){read_buf.append(b,size_t(r));size_t pos;while((pos=read_buf.find('\n'))!=std::string::npos){if(pos>64u*1024u*1024u){disconnect();break;}std::string line=read_buf.substr(0,pos);read_buf.erase(0,pos+1);IpcCommand c;std::string error;if(!parse_incoming_line(line,c,error)){if(c.type==IpcCommandType::Submit&&c.id)c.parse_error=error;else { send_error(c.id,error.empty()?"invalid message":error); continue; }}push_command(std::move(c));}if(client<0)break;if(read_buf.size()>64u*1024u*1024u){disconnect();break;}continue;}if(r==0){disconnect();break;}if(errno==EINTR)continue;if(errno==EAGAIN||errno==EWOULDBLOCK)break;disconnect();break;}}
        if(client>=0&&(fds[2].revents&POLLOUT)){for(;;){if(write_pos>=write_buf.size()){write_buf.clear();write_pos=0;std::lock_guard<std::mutex> l(out_mu_);if(outbox_.empty())break;write_buf=std::move(outbox_.front());outbox_.pop_front();}
            ssize_t w=::send(client,write_buf.data()+write_pos,write_buf.size()-write_pos,MSG_NOSIGNAL);if(w>0){write_pos+=size_t(w);continue;}if(w<0&&errno==EINTR)continue;if(w<0&&(errno==EAGAIN||errno==EWOULDBLOCK))break;disconnect();break;}}
    }if(client>=0)::close(client);
}
} // namespace nvb
