# Sources and third-party notices

Original input PDFs are supplied assessment materials and retain their original copyright notices and authorship. Their inclusion does not grant public redistribution rights. The original assignment document remains external. The unchanged workbook is included at `inputs/data.xlsx`. Original input hashes are recorded in `validation/input_manifest.json`. The academic design report is inventoried as a secondary source and excluded from operating guidance.

Model cards and licenses were checked against primary sources:

[all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): Apache-2.0; sentence embedding model, 384 dimensions. Its ordinary 256-token input limit motivates subwindow embedding.

[FLAN-T5-small model card](https://huggingface.co/google/flan-t5-small): Apache-2.0; default local generator.

[FLAN-T5-base model card](https://huggingface.co/google/flan-t5-base): Apache-2.0; optional comparison generator.

[Sentence Transformers documentation](https://www.sbert.net/): embeddings and local model interface.

[Transformers documentation](https://huggingface.co/docs/transformers/): local model loading and generation.

[FAISS repository](https://github.com/facebookresearch/faiss): MIT license; local inner-product vector search.

[PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license): dual AGPL/commercial licensing. This local assessment uses the open-source distribution; assess its AGPL obligations before redistributing a service or proprietary application.

[scikit-learn](https://scikit-learn.org/stable/): BSD-3-Clause; clustering, preprocessing and regression.

[python-pptx](https://python-pptx.readthedocs.io/): MIT; editable presentations.

Model weights and external libraries are not bundled in the ZIP. Installed package license metadata and dependency versions are captured in `validation/dependency_licenses.csv` and `validation/environment_lock.txt`. Primary source pages identify the models' general capabilities; all project performance numbers come from local executed tests.
