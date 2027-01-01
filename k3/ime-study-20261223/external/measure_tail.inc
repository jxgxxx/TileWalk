
const auto digest = [&](const Answer& a) { return answer_hash(a); };
const auto hits_at = [&](const Answer& a,size_t q) { return overlap(truth.data()+kTop*q,a.ids.data()); };
for (int i=10; i<argc; ++i) {
    const int ef=parse_unsigned(argv[i]);
    require(ef>=20 && ef<=800 && size_t(ef)>=shortlist,"invalid ef");
    params.efSearch=ef;
    track::mode=1;
    track::bytes=4*ef;
    track::allocs=track::frees=track::changed[0]=track::changed[1]=0;
    #include "timing.inc"
    require(track::allocs==2*(32+6*kHeldout) && track::allocs==track::frees && !track::changed[0] && !track::changed[1],"queue allocation");
    if (custom) {
        scorer.trace=true;
        for (size_t q=kCalibration; q<kCalibration+kHeldout; ++q) {
            eligible=served=matrix_rows=0;
            scorer.expansions.clear();
            scorer.scored.clear();
            run(q,check);
            require(digest(check)==digest(outputs[q-kCalibration]),"inconsistent trace answer");
            uint64_t h=UINT64_C(14695981039346656037);
            for (auto v:scorer.expansions) h=mix(h,v);
            for (auto v:scorer.scored) h=mix(h,v);
            auto* exact=truth.data()+q*kTop;
            const auto* candidates=shortlist?shortlist_ids.data():check.ids.data();
            const size_t count=shortlist?shortlist:kTop;
            unsigned seen=0, kept=0, before=0, lost=0, gained=0;
            for (size_t j=0; j<kTop; ++j) {
                const auto id=exact[j];
                const bool found=std::any_of(scorer.scored.begin(),scorer.scored.end(),[&](uint64_t v){return int64_t(v>>32)==id;});
                const bool observed=std::find(candidates,candidates+count,id)!=candidates+count;
                const bool prior=std::find(candidates,candidates+kTop,id)!=candidates+kTop;
                const bool after=std::find(check.ids.begin(),check.ids.end(),id)!=check.ids.end();
                require((!after || observed) && (!observed || found),"invalid candidate set");
                seen+=found;
                kept+=observed;
                before+=prior;
                lost+=prior && !after;
                gained+=after && !prior;
            }
            std::cout << "trace," << ef << ',' << start+q << ',' << h << ',' << eligible << ',' << served << ',' << matrix_rows
                      << ',' << seen << ',' << kept << ',' << before << ',' << lost << ',' << gained << ',' << check.stats.ndis << '\n';
        }
        scorer.trace=false;
    }
    std::cout << "done," << ef << std::endl;
}
active_layout=nullptr;
online_pack::active=nullptr;
