function extract_intervals(snapshot_root, private_dir)
% Process MIMIC PERform AF with the existing SQI and PPI implementation.
addpath(snapshot_root);
load(fullfile(private_dir,'windows.mat'),'raw');
meta=readtable(fullfile(private_dir,'candidates.csv'));
assert(size(raw,1)==height(meta) && size(raw,2)==3750);
fid=fopen(fullfile(private_dir,'intervals.csv'),'w');
assert(fid>0);
closeFile=onCleanup(@() fclose(fid));
fprintf(fid,'id,segment,fold,label,interval_index,time_s,ppi_ms\n');
missing=0; passed=0;
for k=1:height(meta)
    s=raw(k,:).';
    if any(~isfinite(s)), missing=missing+1;continue;end
    y=resample(s,8,5);
    v=export_snapshot_ppi(y);
    if isempty(v), continue;end
    passed=passed+1;
    for h=1:height(v)
        fprintf(fid,'%s,%d,%d,%d,%d,%.9g,%.9g\n',meta.id{k},meta.segment(k),...
            meta.fold(k),meta.label(k),v.interval_index(h),v.time_s(h),v.ppi_ms(h));
    end
end
fprintf('Candidates %d. Missing samples %d. SQI/PPI accepted %d.\n',height(meta),missing,passed);
end
