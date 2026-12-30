function test_quality_window
% Exercise the score mappings and each component-removal mode on a test signal.
t=(0:5999)'/200;
raw=sin(2*pi*1.1*t)+0.08*sin(2*pi*2.2*t);
v=quality_window(raw);
assert(isfinite(v.Q) && v.C>=.8);
scores=[v.qk v.qs v.rh];
weights=[.2 .2 .6];
assert(abs(v.Q-sum(scores.*weights))<1e-12);
modes={'without_kurtosis','without_skewness','without_harmonics'};
for j=1:3
    w=weights;
    w(j)=0;
    u=quality_window(raw,modes{j});
    assert(abs(u.Q-sum(scores.*w)/sum(w))<1e-12);
    assert(u.pass==(u.Q>=.75 && u.C>=.8));
end
intervals=export_snapshot_ppi(raw,'no_sqi');
assert(height(intervals)>5);
assert(all(diff(intervals.interval_index)==1));
assert(all(abs(diff(intervals.time_s)*1000-intervals.ppi_ms(2:end))<1e-8));
end
