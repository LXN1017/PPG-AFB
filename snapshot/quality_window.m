function v=quality_window(raw,mode)
% Score one 30-second PPG window at 200 Hz, systolic pulses oriented upward.
% For Table III, remove one component before normalizing the retained weights.
if nargin<2, mode='full'; end
mode=validatestring(mode,{'full','without_kurtosis','without_skewness','without_harmonics','no_sqi'});
validateattributes(raw, {'numeric'}, {'real','vector','numel',6000,'finite'});
v.raw=double(raw(:));
[z,p,k]=butter(2,[0.5 8]/100,'bandpass');
[sos,g]=zp2sos(z,p,k);
v.y=filtfilt(sos,g,v.raw);y=v.y;
val=find(islocalmin(y)&y==movmin(y,[50 50]));val=val(val>50&val<=5950);
ks=[];ss=[];pk=[];cycles=[];v.C=0;
for j=1:numel(val)-1
    a=val(j);b=val(j+1);seg=y(a:b-1);dur=(b-a)/200;
    if dur<.28 || dur>2 || ~all(isfinite(seg)) || std(seg)==0,continue;end
    [~,loc]=max(seg);pk(end+1)=a+loc-1;cycles(end+1,:)=[a b];
    ks(end+1)=kurtosis(seg,1);ss(end+1)=skewness(seg,1);v.C=v.C+dur/30;
end
v.Q=nan;v.pass=false;v.cycles=cycles;v.K=nan;v.Kmedian=nan;v.S=nan;v.qk=nan;v.qs=nan;v.pk=pk;v.rh=nan;
if strcmp(mode,'no_sqi')
    v.pass=true; % PPI extraction still requires consecutive valid cycles.
    return
end
if ~isempty(ks)
[v.K,j]=max(ks);v.Kmedian=median(ks);v.worst=cycles(j,:);v.S=mean(ss);v.pk=pk;v.cycles=cycles;
v.qk=1/(1+exp((v.K/v.Kmedian-1.4)/.2));v.qs=min(1,max(0,v.S));
end
[P,f]=periodogram(y-mean(y),hann(6000,'periodic'),6000,200);
in=f>=.5&f<=8;v.f=f(in);v.P=P(in);[top,j]=max(v.P);if top<=0, return;end
v.fp=v.f(j); v.total=sum(v.P)/30;
for m=1:3
    v.bounds(m,:)=[max(.5,(m-.45)*v.fp),min(8,(m+.45)*v.fp)];
    ix=abs(v.f-m*v.fp)<=.45*v.fp;v.E(m)=sum(v.P(ix))/30;
end
v.rh=(v.E(1)+2*sum(v.E(2:3)))/(v.total+sum(v.E(2:3)));
weights=[.2 .2 .6];
scores=[v.qk v.qs v.rh];
keep=~strcmp(mode,{'without_kurtosis','without_skewness','without_harmonics'});
if all(isfinite(scores(keep)))
    v.Q=sum(weights(keep).*scores(keep))/sum(weights(keep));
    v.pass=v.Q>=.75 && v.C>=.80;
end
end
