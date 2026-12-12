/*
 * Copyright (c) 2026 hackingotter
 * SPDX-License-Identifier: MIT
 */

/* C11 whole-box CGP. No SAT windows or recursive output constructor. */
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#define N 40
#define S 46
#define A 64
#define H 131072
 typedef struct { int r[3], imm; } Gate;
 typedef struct { Gate g[N]; int out[4]; } Program;
 typedef struct { int e[4], gates, ctx; uint64_t pat, fun, wire; uint64_t live; } Fitness;
 typedef struct { uint64_t iterations, evaluations, neutral, returns, excursions, functions, transitions, novel_ties, retained_ties, repair_calls, hash_saturated; double cpu; int found; Fitness bestfit; double best_cpu; uint64_t best_iter; } Stats;
void cgp_strict_cap_supported(void) {}
int cgp_flags_supported(void){return 1;}
int cgp_stats_flag_supported(void){return 1;}
int cgp_phase_b_supported(void){return 1;}
static int env_flag(const char*name){const char*v=getenv(name);return v&&strcmp(v,"1")==0;}
static uint64_t rng, inputs[6], target[4], evals;
static uint64_t rnd(void){rng^=rng<<13; rng^=rng>>7; rng^=rng<<17; return rng;}
static int pick(int n){return (int)(rnd()%(unsigned)n);}
static uint64_t mix(uint64_t x){x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);}
static uint64_t canon(uint64_t x){return x<~x?x:~x;}
static int dep(int imm,int s){static const int m[3]={0x0F,0x33,0x55};return ((imm^(imm>>(4>>s)))&m[s])!=0;}
/* Select tree over the 8 cells (cell bit p = a<<2|b<<1|c); SEL(s,x1,x0) = s?x1:x0 per bit. */
#define M(k) (-(uint64_t)((f>>(k))&1))
#define SEL(s,x1,x0) ((x0)^(((x0)^(x1))&(s)))
/* PAIR[f&3] = {M(0), M(0)^M(1)}: the c-level select becomes lo^(c&delta). */
static const uint64_t PAIR[4][2]={{0,0},{~UINT64_C(0),~UINT64_C(0)},{0,~UINT64_C(0)},{~UINT64_C(0),0}};
static uint64_t lut(uint64_t a,uint64_t b,uint64_t c,int f){const uint64_t*p0=PAIR[f&3],*p1=PAIR[f>>2&3],*p2=PAIR[f>>4&3],*p3=PAIR[f>>6&3];
 uint64_t c00=p0[0]^(c&p0[1]),c01=p1[0]^(c&p1[1]),c10=p2[0]^(c&p2[1]),c11=p3[0]^(c&p3[1]);return SEL(a,SEL(b,c11,c10),SEL(b,c01,c00));}
/* Per-gate predecoded immediate for repair: m[2k]=M(2k), m[2k+1]=M(2k)^M(2k+1). */
typedef struct{uint64_t m[8];}Dec;
static void decode(int f,Dec*d){for(int k=0;k<4;k++){uint64_t lo=-(uint64_t)((f>>(2*k))&1),hi=-(uint64_t)((f>>(2*k+1))&1);d->m[2*k]=lo;d->m[2*k+1]=lo^hi;}}
static uint64_t lutd(uint64_t a,uint64_t b,uint64_t c,const Dec*d){uint64_t c00=d->m[0]^(c&d->m[1]),c01=d->m[2]^(c&d->m[3]),c10=d->m[4]^(c&d->m[5]),c11=d->m[6]^(c&d->m[7]);return SEL(a,SEL(b,c11,c10),SEL(b,c01,c00));}
#undef M
#undef SEL
void cgp_sim(const Program *p,const uint64_t *in,uint64_t *v){memcpy(v,in,48);for(int i=0;i<N;i++)v[i+6]=lut(v[p->g[i].r[0]],v[p->g[i].r[1]],v[p->g[i].r[2]],p->g[i].imm);}
static void sim(const Program*p,uint64_t*v){cgp_sim(p,inputs,v);evals++;}
/* A4: Fitness in three parts, each computed only on the paths that read it.
   score_core: e[], live, gates (every path). */
static Fitness score_core(const Program*p,const uint64_t*v){Fitness f={0};
 for(int k=0;k<4;k++){f.e[k]=__builtin_popcountll(v[p->out[k]]^target[k]);if(p->out[k]>=6)f.live|=UINT64_C(1)<<(p->out[k]-6);}
 for(int i=N-1;i>=0;i--)if(f.live>>i&1){f.gates++;const Gate*g=&p->g[i];for(int s=0;s<3;s++){int r=g->r[s];if(r>=6&&dep(g->imm,s))f.live|=UINT64_C(1)<<(r-6);}}
 return f;}
/* score_near: archive key (error pattern, active-function hash); erroneous candidates only. */
static void score_near(const Program*p,const uint64_t*v,Fitness*f){
 for(int k=0;k<4;k++)f->pat^=mix((v[p->out[k]]^target[k])+(uint64_t)k);
 for(uint64_t m=f->live;m;m&=m-1)f->fun^=mix(canon(v[__builtin_ctzll(m)+6]));}
/* score_exact: ctx (gates and output fusion) for exact candidates; the wiring hash only feeds
   the transitions statistic. Neither reads v[]. */
static void score_exact(const Program*p,Fitness*f,int wire){int used[S]={0};
 for(uint64_t m=f->live;m;m&=m-1){int i=__builtin_ctzll(m);const Gate*g=&p->g[i];if(wire)f->wire^=mix((uint64_t)i*65537+g->imm*257+g->r[0]*211+g->r[1]*31+g->r[2]);for(int s=0;s<3;s++)if(dep(g->imm,s))used[g->r[s]]=1;}
 int fused=0;for(int k=0;k<4;k++){int o=p->out[k],count=0,dup=0;for(int j=0;j<4;j++)dup+=p->out[j]==o;if(o<6||used[o]||dup!=1)continue;const Gate*g=&p->g[o-6];for(int s=0;s<3;s++)if(dep(g->imm,s)){int seen=0;for(int t=0;t<s;t++)seen|=dep(g->imm,t)&&g->r[t]==g->r[s];count+=!seen;}fused+=count<=2;}f->ctx=2*f->gates-fused;}
static Fitness score_values(const Program*p,const uint64_t*v){Fitness f=score_core(p,v);score_near(p,v,&f);score_exact(p,&f,1);return f;}
static Fitness fitness_v(const Program*p,uint64_t*v){sim(p,v);return score_values(p,v);}
static Fitness fitness(const Program*p){uint64_t v[S];return fitness_v(p,v);}
static int error(Fitness f){return f.e[0]+f.e[1]+f.e[2]+f.e[3];}
static int better(Fitness a,Fitness b){return a.ctx<b.ctx||(a.ctx==b.ctx&&a.gates<b.gates);}
static void change(Program*p,int i){Gate*g=&p->g[i];int s=pick(4);if(s<3)g->r[s]=pick(i+6);else g->imm=pick(256);}
/* Returns the gates whose genes were written; *outs is set when an output tap may have changed. */
static uint64_t mutate(Program*p,uint64_t seed,int*outs){rng=seed?seed:1;uint64_t touched=0;*outs=0;int type=pick(5);if(type==0){p->out[pick(4)]=pick(S);*outs=1;}else if(type==1){int i=pick(N),r=pick(i+6);for(int j=i+1;j<N;j++)for(int s=0;s<3;s++)if(p->g[j].r[s]==i+6){p->g[j].r[s]=r;touched|=UINT64_C(1)<<j;}for(int k=0;k<4;k++)if(p->out[k]==i+6){p->out[k]=r;*outs=1;}}else {int n=type==2?2+pick(3):1;for(int j=0;j<n;j++){int i=pick(N);change(p,i);touched|=UINT64_C(1)<<i;}}return touched;}
void cgp_mutate(Program*p,uint64_t seed){int outs;mutate(p,seed,&outs);}
/* Fit against whole-network output observability, not fixed window boundaries.
   For each gate force 0/1, propagate ALL descendants, choose each LUT cell by
   majority across all observable output rows. Sweep jointly over many gates. */
/* Gates the outputs depend on (same cone as Fitness.live). */
static uint64_t livemask(const Program*p){uint64_t live=0;for(int k=0;k<4;k++)if(p->out[k]>=6)live|=UINT64_C(1)<<(p->out[k]-6);
 for(int i=N-1;i>=0;i--)if(live>>i&1)for(int s=0;s<3;s++){int r=p->g[i].r[s];if(r>=6&&dep(p->g[i].imm,s))live|=UINT64_C(1)<<(r-6);}
 return live;}
/* v holds the complete baseline simulation. The gate must be live.
   Each LUT cell has a constant baseline gate bit, so the baseline and
   complemented simulations provide both alternatives for the entire cell. */
/* desc[i]: gates reachable from gate i through any operand slot (dependent or
   not), so a superset of the gates whose value can change with gate i. Only
   immediates change during repair, so the masks hold for the whole call. */
static void descendants(const Program*p,uint64_t*desc){
 uint64_t fan[N]={0};
 for(int j=0;j<N;j++)for(int s=0;s<3;s++){int r=p->g[j].r[s];if(r>=6)fan[r-6]|=UINT64_C(1)<<j;}
 for(int i=N-1;i>=0;i--){uint64_t d=fan[i],m=fan[i];while(m){int j=__builtin_ctzll(m);m&=m-1;d|=desc[j];}desc[i]=d;}
}
static int fit(Program*p,int i,uint64_t*v,uint64_t live,const uint64_t*desc,const Dec*dec){
 uint64_t alt[S],fixed[4],broken[4],fixable=0;
 memcpy(alt,v,sizeof(alt));
 alt[i+6]=~v[i+6];
 /* Live gates outside desc[i] keep alt==v (v is a consistent simulation). */
 for(uint64_t m=desc[i]&live;m;m&=m-1){
  int j=__builtin_ctzll(m);
  const Gate*q=&p->g[j];
  alt[j+6]=lutd(alt[q->r[0]],alt[q->r[1]],alt[q->r[2]],&dec[j]);
 }
 for(int k=0;k<4;k++){
  int o=p->out[k];
  uint64_t diff=v[o]^alt[o],bad=v[o]^target[k];
  fixed[k]=diff&bad;broken[k]=diff&~bad;
  fixable|=fixed[k];
 }
 /* A cell's gain is at most its fixed rows, so cells without one never flip. */
 if(!fixable)return 0;
 Gate*g=&p->g[i];
 uint64_t a=v[g->r[0]],b=v[g->r[1]],c=v[g->r[2]];
 int imm=g->imm;
 for(int cell=0;cell<8;cell++){
  uint64_t rows=(cell&4?a:~a)&(cell&2?b:~b)&(cell&1?c:~c);
  if(!(rows&fixable))continue;
  int gain=0;
  for(int k=0;k<4;k++){
   gain+=__builtin_popcountll(fixed[k]&rows);
   gain-=__builtin_popcountll(broken[k]&rows);
  }
  if(gain>0)imm^=1<<cell;
 }
 if(imm==g->imm)return 0;
 g->imm=imm;
 uint64_t changed_rows=v[i+6]^lut(a,b,c,imm);
 v[i+6]^=changed_rows;
 /* Gates outside desc[i] are unaffected; visit the rest in program order. */
 for(uint64_t m=desc[i];m;m&=m-1){
  int j=__builtin_ctzll(m);
  if(live>>j&1){
   v[j+6]^=changed_rows&(v[j+6]^alt[j+6]);
  }else{
   /* A later fit can use an ignored operand's truth table. */
   const Gate*q=&p->g[j];
   v[j+6]=lutd(v[q->r[0]],v[q->r[1]],v[q->r[2]],&dec[j]);
  }
 }
 return 1;
}
/* Repair consumes a simulated genotype and keeps all truth tables current. */
static int depmask(int imm){return dep(imm,0)|dep(imm,1)<<1|dep(imm,2)<<2;}
static int wrong(const Program*p,const uint64_t*v){int e=0;for(int k=0;k<4;k++)e+=__builtin_popcountll(v[p->out[k]]^target[k]);return e;}
/* Once no output row is wrong every later fit() is a no-op, so the original
   loop finishes the pass, draws the next pass's offset (if pass<2), changes
   nothing and stops. Stop at once but draw that offset to keep the RNG stream.
   Liveness only changes when the fitted gate's operand dependence does. */
static void repair(Program*p,uint64_t*v,uint64_t live){uint64_t desc[N];descendants(p,desc);Dec dec[N];for(int g=0;g<N;g++)decode(p->g[g].imm,&dec[g]);for(int pass=0;pass<3;pass++){int changed=0,offset=pick(N);for(int j=0;j<N;j++){int i=(offset+j)%N;int dm=depmask(p->g[i].imm);if((live>>i&1)&&fit(p,i,v,live,desc,dec)){changed++;decode(p->g[i].imm,&dec[i]);if(depmask(p->g[i].imm)!=dm)live=livemask(p);if(!wrong(p,v)){if(pass<2)rnd();return;}}}if(!changed)break;}}
int cgp_repair(Program*p,const uint64_t*in,const uint64_t*t,uint64_t seed){memcpy(inputs,in,48);memcpy(target,t,32);rng=seed?seed:1;uint64_t v[S];sim(p,v);repair(p,v,livemask(p));return error(score_values(p,v))==0;}
static void observe_functions(const uint64_t*v,uint64_t live,uint64_t*seen,Stats*st){
 while(live){
  if(st->functions==H){
   st->hash_saturated+=__builtin_popcountll(live);
   return;
  }
  int j=__builtin_ctzll(live);
  live&=live-1;
  uint64_t h=mix(canon(v[j+6]))|1;
  unsigned pos=h&(H-1),probes=0;
  while(seen[pos]&&seen[pos]!=h&&probes<H){pos=(pos+1)&(H-1);probes++;}
  if(probes==H){st->hash_saturated++;continue;}
  if(!seen[pos]){seen[pos]=h;st->functions++;}
 }
}

static int canonical_functions(const uint64_t*v,uint64_t live,uint64_t*out){
 int n=0;
 while(live){
  int j=__builtin_ctzll(live);
  live&=live-1;
  out[n++]=canon(v[j+6]);
 }
 return n;
}

static int novelty(const uint64_t*v,uint64_t live,const uint64_t*reference,int count){
 int novel=0;
 while(live){
  int j=__builtin_ctzll(live);
  live&=live-1;
  uint64_t fn=canon(v[j+6]);
  int k=0;
  while(k<count&&reference[k]!=fn)k++;
  novel+=k==count;
 }
 return novel;
}

/* Mode 2: CPU-s and proposals at the first exact circuit of the last cgp_run in this process
   (-1 = none, or reached before a checkpoint resume). Diagnostics only, not checkpointed. */
static double climb_cpu=-1;static uint64_t climb_iters=0;
void cgp_climb_info(double*cpu,uint64_t*iters){*cpu=climb_cpu;*iters=climb_iters;}
void cgp_run(const Program*start,Program*best,const uint64_t*in,const uint64_t*t,uint64_t seed,double seconds,int mode,Stats*st){
 memcpy(inputs,in,48);memcpy(target,t,32);rng=seed?seed:1;evals=0;memset(st,0,sizeof(*st));clock_t begin=clock();
 Program exact[8],archive[A];Fitness ef[8],af[A];int ne=0,na=0;
 /* Per exact slot (not checkpointed; reset means unknown): eobs = its live functions went through
    observe_functions; enov = its novelty against the start (-1 unknown). Valid for a child
    that inherits the slot's Fitness because its live gates and values are the parent's. */
 unsigned char eobs[8]={0};int enov[8]={-1,-1,-1,-1,-1,-1,-1,-1};Fitness initial=fitness(start);*best=*start;st->bestfit=initial;st->found=!error(initial);if(st->found){exact[ne]=*start;ef[ne++]=initial;}else {archive[na]=*start;af[na++]=initial;}
 static uint64_t seen[H];memset(seen,0,sizeof(seen));int seedg=initial.gates, bestnovel=0;
 /* Size allowance over the seed for the exact population (DESBOXES_CGP_SLACK, default 4). */
 const char *slackenv=getenv("DESBOXES_CGP_SLACK");int slack=slackenv?atoi(slackenv):4; uint64_t basev[S]; sim(start,basev);
 int strict_cap=env_flag("DESBOXES_CGP_STRICT_CAP");
 /* DESBOXES_CGP_REPAIR3=1: repair every 3rd iter so exact-parent mutations are also repaired. */
 int repair3=env_flag("DESBOXES_CGP_REPAIR3");
 /* DESBOXES_CGP_ELITE=1: keep the current best exact circuit pinned in exact[0]. */
 int elite=env_flag("DESBOXES_CGP_ELITE");
 /* DESBOXES_CGP_DYNCAP=1: bound exact/strict checks by min(seedg, best.gates) + slack. */
 int dyncap=env_flag("DESBOXES_CGP_DYNCAP");
 /* Phase B. DESBOXES_CGP_RMAX=n (n>0): error-gated repair. Repair every inexact child with at
    most n wrong bits, from any parent, instead of every 4th (3rd) proposal; skip the rest.
    DESBOXES_CGP_HYGIENE=1: a new near-archive bucket evicts a random slot whose total error is
    more than 16 lower only on the 1/16 exploration draw, like a dominated child. */
 const char *rmaxenv=getenv("DESBOXES_CGP_RMAX");int rmax=rmaxenv?atoi(rmaxenv):0;
 int hygiene=env_flag("DESBOXES_CGP_HYGIENE");
 /* DESBOXES_CGP_STATS=0: skip statistics-only work (function table, wiring hash, family
    transitions incl. the parent re-simulation); functions, hash_saturated and transitions
    stay at their start/checkpoint values. Search is identical either way. Default on. */
 const char *statsenv=getenv("DESBOXES_CGP_STATS");int stats=!(statsenv&&strcmp(statsenv,"0")==0);
 uint64_t base_functions[N];int base_count=canonical_functions(basev,initial.live,base_functions);
 /* Binary checkpoints are local to this build and manifest; runner fingerprints both.
    Checkpoint complete populations, RNG, archive and counters, preserving neutral drift. */
 /* Copy: on Windows getenv (win_compat.h) rotates two buffers, so later calls would clobber it. */
 const char *checkpoint=NULL;char ckpath[4096];{const char*c=getenv("DESBOXES_CGP_CHECKPOINT");if(c){snprintf(ckpath,sizeof(ckpath),"%s",c);checkpoint=ckpath;}}
 double elapsed=0,next_save=60;
 #define STATE_IO(FN) do { \
 FN(exact,sizeof(exact),1,fp); FN(archive,sizeof(archive),1,fp); \
 FN(ef,sizeof(ef),1,fp); FN(af,sizeof(af),1,fp); \
 FN(&ne,sizeof(ne),1,fp); FN(&na,sizeof(na),1,fp); \
 FN(best,sizeof(*best),1,fp); FN(st,sizeof(*st),1,fp); \
 FN(&rng,sizeof(rng),1,fp); FN(&evals,sizeof(evals),1,fp); \
 FN(seen,sizeof(seen),1,fp); FN(&bestnovel,sizeof(bestnovel),1,fp); \
 FN(&elapsed,sizeof(elapsed),1,fp); } while(0)
 if(checkpoint){FILE *fp=fopen(checkpoint,"rb");if(fp){STATE_IO(fread);/* Detect truncated checkpoints with the trailing marker. */
 uint64_t marker=0;size_t n=fread(&marker,sizeof(marker),1,fp);
 fclose(fp);if(n!=1||marker!=UINT64_C(0x4347504c4f4e4731))abort();}}
 /* ELITE pins the best cap-eligible exact circuit; an over-cap best stays reported only. */
 if(elite){int capr=(dyncap&&st->found&&st->bestfit.gates<seedg?st->bestfit.gates:seedg)+slack,e=-1;
  for(int j=0;j<ne;j++)if(ef[j].gates<=capr&&(e<0||better(ef[j],ef[e])))e=j;
  if(st->found&&st->bestfit.gates<=capr&&(e<0||!better(ef[e],st->bestfit))){exact[0]=*best;ef[0]=st->bestfit;if(!ne)ne=1;}
  else if(e>0){Program tp=exact[0];Fitness tf=ef[0];exact[0]=exact[e];ef[0]=ef[e];exact[e]=tp;ef[e]=tf;}}
 #define SAVE() do { char tmp[4096];snprintf(tmp,sizeof(tmp),"%s.tmp",checkpoint);FILE *fp=fopen(tmp,"wb");if(!fp)abort(); \
 STATE_IO(fwrite);uint64_t marker=UINT64_C(0x4347504c4f4e4731);fwrite(&marker,sizeof(marker),1,fp); \
 int bad=ferror(fp);if(fclose(fp)||bad||rename(tmp,checkpoint))abort(); } while(0)
 /* Identity hooks: DESBOXES_CGP_MAX_ITERS stops after that many proposals (0 = clock only);
    DESBOXES_CGP_DUMP=path writes populations, RNG and counters at exit. */
 const char *maxenv=getenv("DESBOXES_CGP_MAX_ITERS");uint64_t max_iters=maxenv?strtoull(maxenv,0,10):0;
 const char *dumpenv=getenv("DESBOXES_CGP_DUMP");char dump[4096]={0};if(dumpenv)snprintf(dump,sizeof(dump),"%s",dumpenv);
 begin=clock();next_save=elapsed+60;
 /* Mode 2 climb from an inexact start (docs/cgp.md "Climb mode for inexact starts"): (1+lambda) on
    total error with neutral acceptance (best child replaces the parent if its key <= the
    parent's), all N slots, repair on children with <= CLIMB_RMAX errors. The key is error,
    then gates over the cap plus all gates (parsimony; DESBOXES_CGP_CLIMB_PARS=0 drops the latter). The first exact
    circuit seeds exact[0] and the mode-1 loop below takes over with the cap raised to the
    ratchet min(N, best gates + CLIMB_SLACK) while that exceeds the job cap. While climbing
    the parent is archive[0] with ne==0, so a checkpoint resumes the climb; climbcap (the
    ratchet base) is rebuilt from the checkpointed best. best/bestfit hold the
    minimum-total-error circuit until the first exact one. */
 climb_cpu=-1;climb_iters=0;int climbcap=mode==2&&error(initial)&&st->found?st->bestfit.gates:0;
 const char*cse=getenv("DESBOXES_CGP_CLIMB_SLACK");int cslack=cse?atoi(cse):4;
 if(mode==2&&!ne&&na){
  const char*le=getenv("DESBOXES_CGP_LAMBDA");int lam=le?atoi(le):4;if(lam<1)lam=1;
  const char*re=getenv("DESBOXES_CGP_CLIMB_RMAX");int rmax=re?atoi(re):64;
  int capg=seedg+slack;
  const char*pe=getenv("DESBOXES_CGP_CLIMB_PARS");int pars=!(pe&&strcmp(pe,"0")==0);
  #define CKEY(f) (error(f)*64+((f).gates>capg?(f).gates-capg:0)+(pars?(f).gates:0))
  Program par=archive[0];Fitness pf=af[0];int done=0;unsigned gens=0;
  for(;;){
   if(!error(pf)){done=1;break;}
   if(gens++%128==0){
    clock_t now=clock();double cpu=elapsed+(double)(now-begin)/CLOCKS_PER_SEC;
    if(!(cpu<seconds))break;
    if(checkpoint&&cpu>=next_save){archive[0]=par;af[0]=pf;na=1;elapsed=cpu;begin=now;SAVE();next_save=elapsed+60;}
   }
   if(max_iters&&st->iterations>=max_iters)break;
   Program bc=par;Fitness bf=pf;int bk=-1;
   for(int c=0;c<lam;c++){
    st->iterations++;Program p=par;int outs;uint64_t touched=mutate(&p,rnd(),&outs);Fitness f;uint64_t v[S];int have=0;
    if(!outs&&!(touched&pf.live))f=pf;
    else {sim(&p,v);have=1;f=score_core(&p,v);int e=error(f);
     if(e){st->excursions++;if(e<=rmax){st->repair_calls++;repair(&p,v,f.live);f=score_core(&p,v);if(!error(f))st->returns++;}}}
    if(bk<0||CKEY(f)<bk){bk=CKEY(f);bc=p;bf=f;}
    if(!st->found&&error(f)<error(st->bestfit)){*best=p;st->bestfit=f;}
    if(!error(f)){if(!have){sim(&p,v);have=1;}score_exact(&p,&f,stats);
     if(!st->found||better(f,st->bestfit)){
      st->best_cpu=elapsed+(double)(clock()-begin)/CLOCKS_PER_SEC;st->best_iter=st->iterations;
      if(!st->found){climb_cpu=st->best_cpu;climb_iters=st->iterations;}
      *best=p;st->bestfit=f;st->found=1;bestnovel=novelty(v,f.live,base_functions,base_count);}}
   }
   if(bk<=CKEY(pf)){par=bc;pf=bf;}
  }
  #undef CKEY
  if(done){exact[0]=par;ef[0]=fitness(&par);ne=1;na=0;eobs[0]=0;enov[0]=-1;climbcap=ef[0].gates;}
  else {archive[0]=par;af[0]=pf;na=1;}
 }
 /* Check immediately on entry/resume, then every 512 proposals. */
 unsigned until_clock_check=0;
 for(;;){
  if(until_clock_check==0){
   clock_t now=clock();
   double cpu=elapsed+(double)(now-begin)/CLOCKS_PER_SEC;
   if(!(cpu<seconds))break;
   if(checkpoint&&cpu>=next_save){
    elapsed=cpu;begin=now;SAVE();next_save=elapsed+60;
   }
   until_clock_check=512;
  }
  until_clock_check--;
  if(max_iters&&st->iterations>=max_iters)break;
  st->iterations++;Program p;Fitness parent;int near=na&&((mode&&st->iterations%2==0)||!ne);int idx=pick(near?na:ne);p=near?archive[idx]:exact[idx];parent=near?af[idx]:ef[idx];
  int capg=(dyncap&&st->found&&st->bestfit.gates<seedg?st->bestfit.gates:seedg)+slack;
  if(climbcap){if(st->bestfit.gates<climbcap)climbcap=st->bestfit.gates;int c=climbcap+cslack<N?climbcap+cslack:N;if(c>capg)capg=c;else climbcap=0;}
  /* A3: a mutation that writes no live gate and no output leaves the live cone, its values
     and every Fitness field unchanged, so inherit the parent's. v[] is simulated lazily for
     the paths that read it (repair, function statistics, novelty). */
  int outs;uint64_t touched=mutate(&p,rnd(),&outs);uint64_t v[S];int have_v=0,inherited=!outs&&!(touched&parent.live);
  #define NEED_V() do{if(!have_v){sim(&p,v);have_v=1;}}while(0)
  Fitness f;if(inherited)f=parent;else {NEED_V();f=score_core(&p,v);}
  int before=error(f);if(before)st->excursions++;
  /* Strict-cap trials keep the near archive and reported best under the
     same cap as the exact population. Check again after repair, which can
     activate a previously ignored operand. */
  if(strict_cap&&f.gates>capg)continue;
  if(mode&&before&&(rmax?before<=rmax:st->iterations%(repair3?3:4)==0)){st->repair_calls++;NEED_V();inherited=0;repair(&p,v,f.live);f=score_core(&p,v);if(!error(f))st->returns++;}
  if(strict_cap&&f.gates>capg)continue;
  if(!error(f)){
   if(!inherited)score_exact(&p,&f,stats);
   if(f.gates<=capg&&!error(parent)&&f.ctx==parent.ctx&&memcmp(&p,near?&archive[idx]:&exact[idx],sizeof(p)))st->neutral++;
   /* Re-observing an observed parent's functions inserts nothing unless the table is full. */
   if(!stats){}
   else if(inherited&&!near&&eobs[idx]){if(st->functions==H)st->hash_saturated+=__builtin_popcountll(f.live);}
   else {NEED_V();observe_functions(v,f.live,seen,st);}
   int novel_known=inherited&&!near?enov[idx]:-1;
   /* Family proxy: >=25% active function replacement AND wiring change. */
   if(stats&&f.gates<=capg&&!error(parent)&&f.wire!=parent.wire){
    uint64_t pv[S],parent_functions[N];
    sim(near?&archive[idx]:&exact[idx],pv);
    int parent_count=canonical_functions(pv,parent.live,parent_functions);
    NEED_V();int novel=novelty(v,f.live,parent_functions,parent_count);
    if(novel>=4&&novel*4>=f.gates)st->transitions++;
   }
   int pinned=0;
   if(!st->found||better(f,st->bestfit)||(f.ctx==st->bestfit.ctx&&f.gates==st->bestfit.gates)){
    int novel=novel_known;if(novel<0){NEED_V();novel=novel_known=novelty(v,f.live,base_functions,base_count);}
    if(st->found&&f.ctx==st->bestfit.ctx&&f.gates==st->bestfit.gates&&novel>0)st->novel_ties++;
    if(!st->found||better(f,st->bestfit)||(f.ctx==st->bestfit.ctx&&f.gates==st->bestfit.gates&&novel>bestnovel)){if(st->found&&f.ctx==st->bestfit.ctx&&f.gates==st->bestfit.gates)st->retained_ties++;
     /* Time of the last strict improvement (statistics only). */
     if(!st->found||better(f,st->bestfit)){st->best_cpu=elapsed+(double)(clock()-begin)/CLOCKS_PER_SEC;st->best_iter=st->iterations;}
     *best=p;st->bestfit=f;st->found=1;bestnovel=novel;}
   }
   if(elite&&f.gates<=capg&&(!ne||better(f,ef[0]))){exact[0]=p;ef[0]=f;eobs[0]=stats;enov[0]=novel_known;if(!ne)ne=1;pinned=1;}
   if(!pinned&&f.gates<=capg){int dst=ne<8?ne++:(elite?1+pick(7):pick(8));exact[dst]=p;ef[dst]=f;eobs[dst]=stats;enov[dst]=novel_known;}
  }else if(mode||!ne){
   if(!inherited)score_near(&p,v,&f); /* not inherited => v[] is simulated */
   /* Pattern/size/function keyed archive; vector Pareto dominance within bucket. */
   int dst=-1;for(int j=0;j<na;j++)if(af[j].pat==f.pat&&af[j].gates==f.gates&&af[j].fun==f.fun){dst=j;break;}
   if(dst<0){if(na<A)dst=na++;else {dst=pick(A);int dominated=1;for(int k=0;k<4;k++)dominated&=f.e[k]>=af[dst].e[k];if((dominated||(hygiene&&error(f)>error(af[dst])+16))&&pick(16))continue;}}
   archive[dst]=p;af[dst]=f;
  }
 }
 st->evaluations=evals;st->cpu=elapsed+(double)(clock()-begin)/CLOCKS_PER_SEC;
 /* Final checkpoint, so a finished trial can be extended with a larger budget. */
 if(checkpoint){elapsed=st->cpu;begin=clock();SAVE();}
 if(dump[0]){FILE *fp=fopen(dump,"wb");if(!fp)abort();uint64_t marker=UINT64_C(0x43475044554d5031);
  fwrite(&marker,sizeof(marker),1,fp);fwrite(&ne,sizeof(ne),1,fp);fwrite(&na,sizeof(na),1,fp);
  fwrite(exact,sizeof(exact),1,fp);fwrite(archive,sizeof(archive),1,fp);fwrite(ef,sizeof(ef),1,fp);fwrite(af,sizeof(af),1,fp);
  fwrite(best,sizeof(*best),1,fp);fwrite(st,sizeof(*st),1,fp);fwrite(&rng,sizeof(rng),1,fp);fwrite(&evals,sizeof(evals),1,fp);
  fwrite(&bestnovel,sizeof(bestnovel),1,fp);if(fclose(fp))abort();}
 #undef SAVE
 #undef STATE_IO
 #undef NEED_V
}
