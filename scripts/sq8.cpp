#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/index_io.h>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) throw std::runtime_error("Usage: sq8 fp32.faiss sq8.faiss");
    std::unique_ptr<faiss::Index> index(faiss::read_index(argv[1]));
    const auto& hnsw = dynamic_cast<const faiss::IndexHNSW&>(*index);
    const auto& storage = dynamic_cast<const faiss::IndexFlat&>(*hnsw.storage);
    faiss::IndexScalarQuantizer sq(index->d, faiss::ScalarQuantizer::QT_8bit, faiss::METRIC_L2);
    sq.train(index->ntotal, storage.get_xb());
    sq.add(index->ntotal, storage.get_xb());
    faiss::write_index(&sq, argv[2]);
}
